"""Make assets/memes/: download blank imgflip templates and write the captions.
Run from the repo root. Needs the Impact font (macOS path below).
"""

import io
import os
import urllib.request

from PIL import Image, ImageDraw, ImageFont

FONT = "/System/Library/Fonts/Supplemental/Impact.ttf"
OUT = "assets/memes"
WIDTH = 700  # final width in px

# name: (template url, [(box x0, y0, x1, y1 as fractions of the image, text, style)])
# style "meme" = white text with black outline, "panel" = plain black text
MEMES = {
    "drake_lora": ("https://i.imgflip.com/30b1gx.jpg", [
        ((0.53, 0.05, 0.97, 0.45), "Retrain all 31,000,000 weights", "panel"),
        ((0.53, 0.55, 0.97, 0.95), "Train 467,000 LoRA weights", "panel"),
    ]),
    "pigeon_car": ("https://i.imgflip.com/1o00in.jpg", [
        ((0.02, 0.66, 0.50, 0.78), "Carvana UNet", "meme"),
        ((0.70, 0.34, 0.98, 0.44), "teeth", "meme"),
        ((0.05, 0.84, 0.95, 0.98), "Is this a car?", "meme"),
    ]),
    "expanding_brain_rank": ("https://i.imgflip.com/1jwhww.jpg", [
        ((0.03, 0.02, 0.47, 0.23), "rank 64", "panel"),
        ((0.03, 0.27, 0.47, 0.48), "rank 16", "panel"),
        ((0.03, 0.52, 0.47, 0.71), "rank 8", "panel"),
        ((0.03, 0.76, 0.47, 0.98), "rank 1: almost as good", "panel"),
    ]),
    "this_is_fine": ("https://imgflip.com/s/meme/This-Is-Fine.jpg", [
        ("top", "Training from scratch beats my pretrained Carvana model", "panel"),
    ]),  # the template already says "THIS IS FINE." in the speech bubble
    "two_buttons_base": ("https://i.imgflip.com/1g8my4.jpg", [
        ((0.10, 0.115, 0.41, 0.195), "Pick any pretrained model", "panel"),
        ((0.47, 0.062, 0.76, 0.137), "Pick a base that knows similar things", "panel"),
        ((0.05, 0.86, 0.95, 0.94), "me before reading the results", "meme"),
    ]),
    "success_kid_merge": ("https://i.imgflip.com/1bhk.jpg", [
        ((0.03, 0.02, 0.97, 0.20), "Merged LoRA into the weights", "meme"),
        ((0.03, 0.78, 0.97, 0.97), "Zero extra inference cost", "meme"),
    ]),
    "one_does_not_simply": ("https://i.imgflip.com/1bij.jpg", [
        ((0.03, 0.02, 0.97, 0.18), "One does not simply", "meme"),
        ((0.03, 0.80, 0.97, 0.97), "fine-tune Flux on a laptop", "meme"),
    ]),
    "distracted_lora": ("https://i.imgflip.com/1ur9b0.jpg", [
        ((0.50, 0.50, 0.74, 0.68), "ML engineers", "meme"),
        ((0.75, 0.52, 0.995, 0.84), "full fine-tuning (118 MB per task)", "meme"),
        ((0.13, 0.66, 0.45, 0.90), "LoRA (1.8 MB per task)", "meme"),
    ]),
}


def wrap(text, font, width):
    """Greedy word wrap so each line fits in `width` px."""
    lines = []
    for word in text.split():
        if lines and font.getlength(lines[-1] + " " + word) <= width:
            lines[-1] += " " + word
        else:
            lines.append(word)
    return lines


def draw_text(img, box, text, style):
    """Draw `text` centred in `box`, shrinking the font until it fits."""
    x0, y0, x1, y1 = box
    draw = ImageDraw.Draw(img)
    for size in range(120, 8, -2):
        font = ImageFont.truetype(FONT, size)
        stroke = max(2, size // 15) if style == "meme" else 0
        lines = wrap(text, font, x1 - x0 - 2 * stroke)
        line_h = size * 1.1
        fits = all(font.getlength(line) + 2 * stroke <= x1 - x0 for line in lines)
        if fits and line_h * len(lines) <= y1 - y0:
            break
    y = (y0 + y1) / 2 - line_h * len(lines) / 2
    for line in lines:
        x = (x0 + x1) / 2 - font.getlength(line) / 2
        if style == "meme":
            draw.text((x, y), line, font=font, fill="white", stroke_width=stroke, stroke_fill="black")
        else:
            draw.text((x, y), line, font=font, fill="black")
        y += line_h


def make(name, url, captions):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    img = Image.open(io.BytesIO(urllib.request.urlopen(req).read())).convert("RGB")
    if img.width > WIDTH:
        img = img.resize((WIDTH, round(img.height * WIDTH / img.width)), Image.LANCZOS)
    w, h = img.size
    for box, text, style in captions:
        if box == "top":  # add a white caption band above the image
            band = h // 3
            canvas = Image.new("RGB", (w, h + band), "white")
            canvas.paste(img, (0, band))
            img, h = canvas, h + band
            box = (0.03 * w, 0.05 * band, 0.97 * w, 0.95 * band)
        else:
            box = (box[0] * w, box[1] * h, box[2] * w, box[3] * h)
        draw_text(img, box, text, style)
    img = img.quantize(256)  # 256-colour palette keeps each PNG small
    img.save(os.path.join(OUT, name + ".png"), optimize=True)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for name, (url, captions) in MEMES.items():
        make(name, url, captions)
        print("saved", name)
