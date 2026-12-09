import os
import sys
import time
import numpy as np

TITLE = "ASCII Jellyfish"
DURATION = 24.0
FPS = 30
ACCENT = (255, 100, 200)
GLOW = 0.05
MUSIC = {"seed": 331, "mode": "minor"}

LEVELS = [" ", ".`'", "::,-~", "=+*^", "ijltrxz/\\|", "oecnuv()", "0O8B&%", "#@$QW"]

SCALE = 30.0
WIDTH = 1.2
HEIGHT = 0.62
TILT = 0.3
BEAT = 0.7
SQUEEZE = 0.2
ARMS = 20
SNOW = 70
S = {}


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def palette(lum):
    xs = [0.0, 0.3, 0.65, 1.0]
    cols = [(40, 6, 34), (170, 40, 130), (255, 100, 200), (255, 238, 250)]
    return np.stack([np.interp(lum, xs, [c[i] for c in cols]) for i in range(3)], -1)


def beat(t):
    u = (t * BEAT) % 1.0
    return np.where(u < 0.25, smooth(u / 0.25), 1 - smooth((u - 0.25) / 0.75))


def unit(lat, phi):
    return np.stack([np.cos(lat) * np.sin(phi), np.sin(lat), np.cos(lat) * np.cos(phi)], -1)


def draw(acc, cam, x, y, z, w):
    yv = y * np.cos(TILT) - z * np.sin(TILT) + cam[1]
    j = np.round((x + cam[0]) * SCALE + S["cols"] / 2)
    i = np.round(S["rows"] / 2 - yv * SCALE / 2)
    ok = (j >= 0) & (j < S["cols"]) & (i >= 0) & (i < S["rows"])
    np.add.at(acc, (i[ok].astype(int), j[ok].astype(int)), w[ok])


def bell(x, y, c):
    W = WIDTH * (1 - SQUEEZE * c)
    H = HEIGHT * (1 + 0.12 * c)
    sn, cs = np.sin(TILT), np.cos(TILT)
    a, k = y * cs, -y * sn
    A = sn**2 / H**2 + cs**2 / W**2
    B = 2 * (a * sn / H**2 + k * cs / W**2)
    D = B * B - 4 * A * (x * x / W**2 + a * a / H**2 + k * k / W**2 - 1)

    glow = np.zeros_like(x)
    for side in (1, -1):
        z = (-B + side * np.sqrt(np.maximum(D, 0))) / (2 * A)
        Y, Z = a + sn * z, k + cs * z
        lat = np.arcsin(np.clip(Y / H, -1, 1))
        phi = np.arctan2(x, Z)
        p = unit(lat, phi)
        ring = 0
        for q in S["rings"]:
            d = np.arccos(np.clip(p @ q, -1, 1))
            ring = ring + np.exp(-((d - 0.24) / 0.06) ** 2)
        canal = np.exp(-6 * (1 - np.cos(16 * phi))) * (lat < 1.25)
        n = np.stack([x / W**2, Y / H**2, Z / W**2])
        face = np.abs(n[1] * sn + n[2] * cs)
        face = face / np.linalg.norm(n, axis=0)
        skin = (0.15 + 0.4 * canal + 1.6 * ring) / (face + 0.6)
        skin = skin + 1.2 * np.exp(-((lat + 0.12) / 0.07) ** 2)
        glow = glow + np.where((D > 0) & (lat > -0.15), skin, 0)
    return glow


def setup(cols, rows):
    rng = np.random.default_rng(25)
    i, j = np.mgrid[0:rows, 0:cols]
    ts = np.arange(0, 24.05, 0.01)
    S.update(
        cols=cols,
        rows=rows,
        x=(j - cols / 2) / SCALE,
        y=-(i - rows / 2) * 2 / SCALE,
        rings=[unit(1.0, np.pi / 4 + k * np.pi / 2) for k in range(4)],
        tphi=np.linspace(0, 2 * np.pi, ARMS, endpoint=False) + rng.uniform(-0.05, 0.05, ARMS),
        tlen=rng.uniform(1.3, 2.2, ARMS),
        tph=rng.uniform(0, 6.3, ARMS),
        s=np.linspace(0, 1, 44),
        s2=np.linspace(0, 1.4, 70),
        ts=ts,
        rise=np.cumsum(0.05 + 0.45 * beat(ts)) * 0.01,
        snow=(
            rng.uniform(-2, 2, SNOW),
            rng.uniform(-2.1, 2.1, SNOW),
            rng.uniform(0, 6.3, SNOW),
            rng.uniform(0.6, 2.0, SNOW),
        ),
    )


def frame(t):
    R, C = S["rows"], S["cols"]
    c = beat(t)
    cam = (0.08 * np.sin(0.3 * t), 0.75 + 0.1 * c)
    acc = np.zeros((R, C))
    glow = bell(S["x"] - cam[0], S["y"] - cam[1], c)

    a, L = S["tphi"][:, None], S["tlen"][:, None]
    s = S["s"][None, :] * L
    lag = beat(t - 0.3 * s)
    rr = WIDTH * (1 - SQUEEZE * c) + s * (0.05 + 0.2 * (1 - lag))
    sway = 0.22 * s * np.sin(2.4 * s - 3.0 * t + S["tph"][:, None])
    y = -0.1 * HEIGHT - s * (1 - 0.08 * lag)
    draw(
        acc,
        cam,
        rr * np.sin(a) + sway * np.cos(a),
        y,
        rr * np.cos(a) - sway * np.sin(a),
        0.5 * np.exp(-s / 1.6) + 0 * a,
    )

    s = S["s2"]
    for k in range(4):
        a = np.pi / 4 + k * np.pi / 2 + 0.3 * np.sin(0.4 * t)
        r = 0.12 + 0.22 * s * (1 - 0.5 * beat(t - 0.25 * s))
        r = r + 0.06 * np.sin(7 * s - 2.2 * t + k)
        w = 0.45 * (0.6 + 0.4 * np.sin(25 * s)) * np.exp(-s / 1.6)
        for d in (-0.035, 0.0, 0.035):
            draw(acc, cam, (r + d) * np.sin(a), -0.05 - s, (r + d) * np.cos(a), w)

    lum = 1 - np.exp(-1.3 * acc - 0.6 * glow)
    lum = lum * (0.4 + 0.6 * smooth(t / 1.2))
    rgb = palette(lum)

    sx, sy, ph, fr = S["snow"]
    up = np.interp(t, S["ts"], S["rise"])
    yy = (sy - up + 2.1) % 4.2 - 2.1
    xx = sx + 0.05 * np.sin(0.5 * t + ph)
    j = np.clip(np.round(xx * SCALE + C / 2), 0, C - 1).astype(int)
    i = np.clip(np.round(R / 2 - yy * SCALE / 2), 0, R - 1)
    tw = 0.5 + 0.5 * np.sin(t * fr + ph)
    bg = np.zeros((R, C))
    bg[i.astype(int), j] = 0.14 + 0.3 * tw**2
    sky = np.zeros((R, C, 3))
    sky[i.astype(int), j] = np.array([200, 150, 230]) * (0.3 + 0.7 * tw[:, None])
    empty = lum < 0.1
    lum = np.where(empty, bg, lum)
    rgb = np.where(empty[..., None], sky, rgb)

    hud = [
        f"pulse {int(t * BEAT) + 1:2d}",
        f"bell width {int(100 * (1 - SQUEEZE * c)):3d} %",
        "brain 0 heart 0 bones 0",
    ]

    return lum, rgb, hud


if __name__ == "__main__":
    # Pega o tamanho do terminal (ou usa 100x40 como padrão)
    try:
        term = os.get_terminal_size()
        cols, rows = term.columns, term.lines - 2
    except OSError:
        cols, rows = 100, 40

    setup(cols, rows)
    chars = [lvl[0] for lvl in LEVELS]
    start = time.perf_counter()

    sys.stdout.write("\033[?25l\033[2J")  # Esconde o cursor e limpa a tela
    try:
        while True:
            t = (time.perf_counter() - start) % DURATION
            lum, rgb, hud = frame(t)

            idx = np.clip((lum * len(chars)).astype(int), 0, len(chars) - 1)
            rgb_i = np.clip(rgb, 0, 255).astype(int)

            lines = []
            for r in range(rows):
                row_str = []
                for c_idx in range(cols):
                    ch = chars[idx[r, c_idx]]
                    if ch == " ":
                        row_str.append(" ")
                    else:
                        R_, G_, B_ = rgb_i[r, c_idx]
                        row_str.append(f"\033[38;2;{R_};{G_};{B_}m{ch}")
                lines.append("".join(row_str))

            output = "\033[H" + "\n".join(lines) + f"\033[0m\n {' | '.join(hud)}"
            sys.stdout.write(output)
            sys.stdout.flush()

            time.sleep(max(0, 1 / FPS - (time.perf_counter() - start - t) % (1 / FPS)))
    except KeyboardInterrupt:
        pass
    finally:
        sys.stdout.write("\033[0m\033[?25h\n")  # Restaura cor e cursor