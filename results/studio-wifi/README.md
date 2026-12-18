# Studio Wi-Fi validation on M1 Pro

18 December 2026 · [Launch and client settings](../../docs/studio-wifi.md) · [Returned model catalog](models.json) · [Host tests](host.log) · [Chromium results](../../output/playwright/media-1797597769465/report.json)

The previous process on 8080 listened only on loopback. The new launchers were exercised on temporary port 18947 so the existing Studio session and its files would survive.

| Check | Observation |
|---|---|
| Unified launcher | One PID listened on loopback and the private Wi-Fi address. Both returned the same seven model and backend IDs. Qwen4 advertised 204,800 positions and Inkling 16,384. |
| Studio launcher | Both addresses were reachable with 16,384 positions per chat model. |
| Mac-only mode | Only loopback accepted connections. Both unified launchers reported a busy port without killing the current owner. |
| Wi-Fi access | Missing key returned 401. Wrong Origin returned 403. The administrative status route was unavailable remotely. The key file had mode 0600. |
| Real media request | VTracer received the [transparent logo](../media/arrow/logo.png) through Wi-Fi. The same job was visible over loopback. Its SVG matched the [prior result](../media/arrow/vtracer-rerun/art.svg) byte for byte. The PNG range request returned 206. The aggregate peak was 63,701,976 bytes with zero swap-out growth and confirmed worker release. |
| Authenticated browser | Desktop and mobile Chromium contexts traced a PNG, edited and previewed SVG, downloaded both formats and reloaded their session. Four jobs and four downloads succeeded. |
| Chat integration | OpenCode 1.18.33 used the Wi-Fi configuration and both model IDs against an authenticated loopback test listener with simulated inference. Socket tests covered streaming, token counting, downloads, cancellation and rejection of invalid credentials. |
| Regression suite | 256 passed, four optional Metal tests skipped. The temporary servers closed their sockets and removed their private job directories. |

The HTTP and browser checks used the Mac's own Wi-Fi address from that Mac. They cannot verify another device's firewall or router path. No full neural generation was repeated. The Mac had 3,549 MiB available after the real logo request, below the guarded chat startup thresholds. A prior vectorization request in the existing session had stopped after a system swap-out. All admission and runtime protections remain enabled.
