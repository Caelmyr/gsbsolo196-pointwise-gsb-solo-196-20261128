# SeamFolio

SeamFolio measures marked neutral swatches where three photographs meet in a tabletop display mosaic. It retains the original detector image, acquisition footprint and saved findings.

Open sample M-24 or import a registered mosaic photo. Use **Mosaic seam ledger** to measure the six original swatches and the separate signed swatch of panel B. Mark opposite corners of the inspection window. With **Mounted seam receipt**, choose the saved original and inspect the same locations on an independently imported photo. Use **Native gray sample row** to inspect individual RGB codes, signed scale ticks and actual acquisition gaps. The stock tools inspect the surrounding material separately.

M-24 uses procedural images. The native gray readings apply the configured neutral scale within its measured detector window. The default calibration is 128 at zero, eight detector codes a tick, and a maximum RGB channel spread of four. The comparison needs the same raster, orientation and detector spacing.

Run `docker compose up -d --build` and open http://127.0.0.1:8287/. The Compose volume retains imported images and saved results across container replacement.
