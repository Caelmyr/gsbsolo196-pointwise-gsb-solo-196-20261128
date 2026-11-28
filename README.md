# SeamFolio

SeamFolio measures marked neutral swatches where three photographs meet in a tabletop display mosaic. It retains the original detector image, acquisition footprint and saved findings.

Open sample M-24 or import a registered mosaic photo. Use **Mosaic seam ledger** to measure the six original swatches and the separate signed swatch of panel B. Mark opposite corners of the inspection window. With **Mounted seam receipt**, choose the saved original and inspect the same locations on an independently imported photo. Use **Native gray sample row** to inspect individual RGB codes, signed scale ticks and actual acquisition gaps. The stock tools inspect the surrounding material separately.

For the lightbox corner mark, **Panel stock cuttable stencil** reads the framed black and white artwork on a cell grid. Measured dark cells are cut openings, measured light cells stay as paper, and cells outside the support mask stay explicitly unread rather than becoming invented readings. It plans the minimum-cell set of edits so every kept paper cell reaches the frame border through up/down/left/right neighbours, while the two marked registration white dots never receive ink. Each change reports whether an ink-ring segment is bridged out or a white eye is inked. Save the adopted plate, then use **Panel stock repeat spray check** on a same-grid spray photo: one shared horizontal shift (in place, one cell left, or one cell right) is tested against both registration dots and the whole plate. A plate is only verifiable when one shift confirms every read cell; all three positions contradicted by real reads is a mismatch, while only missing reads leave the check pending.

M-24 uses procedural images. The native gray readings apply the configured neutral scale within its measured detector window. The default calibration is 128 at zero, eight detector codes a tick, and a maximum RGB channel spread of four. The comparison needs the same raster, orientation and detector spacing.

Run `docker compose up -d --build` and open http://127.0.0.1:8287/. The Compose volume retains imported images and saved results across container replacement.
