# Stilltone — Photo Color Lab

An open-source experiment in browser-based colorization and restoration of user-owned monochrome photographs.

## Current prototype
- Local image selection and preview (the photo is not uploaded).
- Four experimental tone-mapping looks.
- Brightness, contrast, and hue adjustments.
- Full-resolution PNG export at the original image dimensions.

**Important:** The current looks are deterministic tone-mapping treatments, not AI colorization or historically accurate color reconstruction. AI inference, restoration, and genuine high-resolution enhancement are planned development work and are not yet implemented.

## Run locally
Open `index.html` in a modern browser. No build step or server is required.

## Privacy
The current prototype processes the selected image in the browser and does not send it to a server.

## Roadmap
1. Integrate a properly licensed, open-weight colorization model that can run locally where supported.
2. Add model/runtime capability checks and a clear fallback for unsupported devices.
3. Add restoration tools and compare output quality on varied photographs.
4. Add accessible controls, tests, and deployment instructions.
5. Review model weights, dependencies, and license obligations before public release.

## License
The application code is released under the MIT License. Model weights and third-party dependencies, when added, may have separate licenses.


Deployment setup: GitHub Pages is enabled by the repository workflow.
