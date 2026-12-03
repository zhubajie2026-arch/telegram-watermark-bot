import asyncio
import hashlib
import hmac
import json
import logging
import os
import signal
import threading
from collections import OrderedDict
from concurrent.futures import TimeoutError as HandoffTimeout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from time import perf_counter

import cv2
import numpy as np
from PIL import Image
from telegram import InputFile, InputMediaPhoto, Message, Update
from telegram.error import RetryAfter, TelegramError
from telegram.ext import Application, CommandHandler, ContextTypes, MessageHandler, filters

from engine import detect_watermark, templates
from photo_model import PhotoModel, model_file

LOG = logging.getLogger("watermark")
MAX_FILE_SIZE = 18 * 1024 * 1024
MAX_PHOTOS = 9
MAX_PIXELS = 20_000_000
MAX_IMAGE_SIDE = 1600
ALBUM_IDLE_SECONDS = 0.65
ALBUM_MAX_WAIT_SECONDS = 2.0
WEBHOOK_PATH = "/telegram/webhook"
MAX_UPDATE_BYTES = 512 * 1024
MAX_PENDING_UPDATES = 128
RECENT_UPDATE_LIMIT = 512
SUPPORTED_DOCUMENTS = ("image/jpeg", "image/png", "image/webp")


class HealthHandler(BaseHTTPRequestHandler):
    def do_HEAD(self):
        self.respond(False)

    def do_GET(self):
        self.respond(True)

    def respond(self, include_body):
        healthy = self.path in ("/", "/health")
        self.send_payload(200 if healthy else 404, b"ok\n" if healthy else b"not found\n", include_body)

    def send_payload(self, status, payload=b"", include_body=True):
        self.send_response(status)
        self.send_header("Content-Type", "text/plain")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        if include_body:
            self.wfile.write(payload)

    def do_POST(self):
        listener = getattr(self.server, "webhook", None)
        if self.path != WEBHOOK_PATH or listener is None:
            self.send_payload(404)
            return
        offered = self.headers.get("X-Telegram-Bot-Api-Secret-Token", "").encode("latin-1")
        if not hmac.compare_digest(offered, listener.secret):
            self.send_payload(403)
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self.send_payload(400)
            return
        if size <= 0 or size > MAX_UPDATE_BYTES:
            self.send_payload(413 if size > MAX_UPDATE_BYTES else 400)
            return
        self.connection.settimeout(5)
        try:
            data = self.rfile.read(size)
            if len(data) != size:
                self.send_payload(400)
                return
            update = json.loads(data)
        except (UnicodeError, ValueError, OSError):
            self.send_payload(400)
            return
        if not isinstance(update, dict) or type(update.get("update_id")) is not int:
            self.send_payload(400)
            return
        self.send_payload(listener.deliver(update))

    def log_message(self, format, *args):
        return



class WebhookUpdates:
    def __init__(self, app, secret):
        self.app = app
        self.secret = secret.encode("ascii")
        self.loop = asyncio.get_running_loop()
        self.seen = OrderedDict()
        self.accepting = True

    def deliver(self, payload):
        delivery = asyncio.run_coroutine_threadsafe(self.enqueue(payload), self.loop)
        try:
            return delivery.result(timeout=3)
        except HandoffTimeout:
            delivery.cancel()
            return 503

    async def enqueue(self, payload):
        if not self.accepting:
            return 503
        update_id = payload["update_id"]
        if update_id in self.seen:
            return 200
        try:
            update = Update.de_json(payload, self.app.bot)
        except (TypeError, ValueError, KeyError):
            return 400
        try:
            self.app.update_queue.put_nowait(update)
        except asyncio.QueueFull:
            return 503
        self.seen[update_id] = None
        if len(self.seen) > RECENT_UPDATE_LIMIT:
            self.seen.popitem(last=False)
        return 200


async def run_webhook(app, health, url, secret):
    stopping = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stopping.set)
    async with app:
        await app.start()
        health.webhook = WebhookUpdates(app, secret)
        try:
            registered = await retry_flood_limit(
                lambda: app.bot.set_webhook(
                    url=f"{url.rstrip('/')}{WEBHOOK_PATH}",
                    secret_token=secret,
                    allowed_updates=(Update.MESSAGE,),
                    max_connections=1,
                    drop_pending_updates=False,
                )
            )
            if not registered:
                raise RuntimeError("Telegram webhook registration failed")
            await connected(app)
            LOG.info("WATERMARK_TRANSPORT mode=webhook")
            await stopping.wait()
        finally:
            health.webhook.accepting = False
            await app.stop()


def process_photo(data, model):
    with Image.open(BytesIO(data), formats=("JPEG", "PNG", "WEBP")) as image:
        width, height = image.size
        if width * height > MAX_PIXELS or min(width, height) < 150:
            raise ValueError("unsupported image size")
        if getattr(image, "n_frames", 1) != 1:
            raise ValueError("animated image")

    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("invalid image")
    max_side = max(image.shape[:2])
    if max_side > MAX_IMAGE_SIDE:
        scale = MAX_IMAGE_SIDE / max_side
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    mask = detect_watermark(image)
    if mask is None:
        return None
    cleaned = model.repair(image, mask)
    ok, encoded = cv2.imencode(".jpg", cleaned, (cv2.IMWRITE_JPEG_QUALITY, 95))
    if not ok:
        raise ValueError("JPEG encoding failed")
    return encoded.tobytes()


async def retry_flood_limit(operation):
    try:
        return await operation()
    except RetryAfter as failure:
        delay = failure.retry_after
        seconds = delay.total_seconds() if hasattr(delay, "total_seconds") else float(delay)
        # Avoid keeping jobs queued indefinitely across repeated flood waits.
        if seconds > 12:
            raise
        await asyncio.sleep(seconds + 0.1)
        return await operation()


class WatermarkBot:
    def __init__(self, model):
        self.model = model
        self.albums: dict[tuple[int, str], dict[int, Message]] = {}
        self.last_arrival: dict[tuple[int, str], float] = {}
        self.workers = asyncio.Semaphore(2)
        self.inference = asyncio.Semaphore(1)
        self.active_jobs = asyncio.Semaphore(4)

    async def start(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        await update.effective_message.reply_text(
            "直接发图片或转发相册，我会自动去除支持的水印。一次最多 9 张。"
        )

    async def receive(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        message = update.effective_message
        received_at = perf_counter()
        if not message.media_group_id:
            context.application.create_task(self.complete([message], received_at), update)
            return

        key = (message.chat_id, message.media_group_id)
        self.last_arrival[key] = received_at
        pending = self.albums.get(key)
        if pending is not None:
            pending[message.message_id] = message
            return
        self.albums[key] = {message.message_id: message}
        context.application.create_task(self.collect(key, received_at), update)

    async def collect(self, key, received_at):
        try:
            while True:
                now = perf_counter()
                ready_at = min(
                    self.last_arrival[key] + ALBUM_IDLE_SECONDS,
                    received_at + ALBUM_MAX_WAIT_SECONDS,
                )
                if now >= ready_at:
                    messages = sorted(self.albums[key].values(), key=lambda item: item.message_id)
                    break
                await asyncio.sleep(ready_at - now)
        finally:
            self.albums.pop(key, None)
            self.last_arrival.pop(key, None)
        await self.complete(messages, received_at)

    async def one(self, message):
        photo = message.photo[-1] if message.photo else message.document
        if photo.file_size and photo.file_size > MAX_FILE_SIZE:
            return "file", None
        async with self.workers:
            data = await retry_flood_limit(
                lambda: self.download(photo)
            )
            if len(data) > MAX_FILE_SIZE:
                return "file", None
            async with self.inference:
                result = await asyncio.to_thread(process_photo, data, self.model)
        return ("ok", result) if result is not None else ("no_match", None)

    @staticmethod
    async def download(photo):
        asset = await photo.get_file()
        return await asset.download_as_bytearray()

    @staticmethod
    def file(data, index, *, attach=False):
        return InputFile(data, filename=f"clean_{index:02d}.jpg", attach=attach)

    async def complete(self, messages, received_at):
        anchor = messages[0]
        count = len(messages)
        try:
            if count > MAX_PHOTOS:
                await anchor.reply_text("一次最多处理 9 张图片，请分两次发送。")
                return
            async with self.active_jobs:
                started = perf_counter()
                results = await asyncio.gather(
                    *(self.one(message) for message in messages), return_exceptions=True
                )
                media = []
                unsupported = 0
                failed = 0
                for index, item in enumerate(results, 1):
                    if isinstance(item, BaseException):
                        LOG.warning("WATERMARK_IMAGE_ERROR type=%s", type(item).__name__)
                        failed += 1
                    elif item[0] == "ok":
                        media.append((index, item[1]))
                    elif item[0] == "no_match":
                        unsupported += 1
                    else:
                        failed += 1
                done = len(media)
                if not done:
                    caption = ("没有识别到当前支持的水印，图片没有改动。"
                               if not failed else "图片未能处理，请检查格式或文件大小后重试。")
                    await retry_flood_limit(lambda: anchor.reply_text(caption))
                    return
                caption = ("✅ 水印已去除" if count == 1 else f"✅ 完成 {done}/{count} 张")
                if unsupported:
                    caption += f"\n{unsupported} 张未识别到支持的水印。"
                if failed:
                    caption += f"\n{failed} 张处理失败，请重新发送。"
                processed = perf_counter()
                if done == 1:
                    index, data = media[0]
                    await retry_flood_limit(
                        lambda: anchor.reply_photo(self.file(data, index), caption=caption)
                    )
                else:
                    await retry_flood_limit(
                        lambda: anchor.reply_media_group([
                            InputMediaPhoto(self.file(data, index, attach=True), caption=caption if i == 0 else None)
                            for i, (index, data) in enumerate(media)
                        ])
                    )
                LOG.info(
                    "WATERMARK_COMPLETE total=%d returned=%d processing_ms=%d elapsed_ms=%d",
                    count, done, int((processed - started) * 1000),
                    int((perf_counter() - received_at) * 1000),
                )
        except TelegramError as failure:
            LOG.warning("WATERMARK_REPLY_ERROR type=%s", type(failure).__name__)


async def connected(application):
    LOG.info("WATERMARK_TELEGRAM_CONNECTED username=%s", application.bot.username)


async def on_error(update, context):
    LOG.error("WATERMARK_UPDATE_ERROR type=%s", type(context.error).__name__)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    token = os.environ.get("BOT_TOKEN", "").strip()
    if not token:
        raise SystemExit("BOT_TOKEN must be set")
    templates()
    model = PhotoModel(model_file())
    LOG.info("WATERMARK_MODEL_READY name=MI-GAN")
    health = ThreadingHTTPServer(("0.0.0.0", int(os.environ.get("PORT", "10000"))), HealthHandler)
    threading.Thread(target=health.serve_forever, daemon=True).start()
    handlers = WatermarkBot(model)
    webhook_url = os.environ.get("RENDER_EXTERNAL_URL", "").strip()
    builder = Application.builder().token(token).connection_pool_size(16).post_init(connected)
    if webhook_url:
        builder.updater(None).update_queue(asyncio.Queue(maxsize=MAX_PENDING_UPDATES))
    app = builder.build()
    app.add_handler(CommandHandler("start", handlers.start))
    image_filter = filters.PHOTO
    for mime_type in SUPPORTED_DOCUMENTS:
        image_filter |= filters.Document.MimeType(mime_type)
    app.add_handler(MessageHandler(filters.ChatType.PRIVATE & image_filter, handlers.receive))
    app.add_error_handler(on_error)
    LOG.info("WATERMARK_READY max_photos=%d", MAX_PHOTOS)
    try:
        if webhook_url:
            webhook_secret = hashlib.sha256(f"watermark-webhook:{token}".encode()).hexdigest()
            asyncio.run(run_webhook(app, health, webhook_url, webhook_secret))
        else:
            LOG.info("WATERMARK_TRANSPORT mode=polling")
            app.run_polling(allowed_updates=(Update.MESSAGE,))
    finally:
        health.shutdown()
        health.server_close()


if __name__ == "__main__":
    main()

