# Stilltone — Photo Color Lab

An open-source experiment in browser-based colorization and restoration of user-owned monochrome photographs.

## Current prototype
- Local image selection and preview (the selected photograph is not uploaded).
- Four experimental looks, now applied to the DDColor result when inference has been run.
- Brightness, contrast, and hue adjustments.
- Full-resolution PNG export at the original image dimensions.
- Optional in-browser DDColor-tiny inference through ONNX Runtime Web (WASM).

## DDColor integration (experimental)
Choose a photograph and press **Colorize with DDColor**. On first use, the browser downloads the DDColor-tiny ONNX model (approximately 130 MB) from Hugging Face; subsequent use in the same browser may reuse the browser's HTTP cache. Inference runs locally in the browser. The model predicts chroma from image content; it does not produce object labels or guarantee historically correct colors.

The integration uses the `edgetools/ddcolor` ONNX export of upstream DDColor-tiny, with Apache-2.0 licensing stated by its model card. The upstream project is [piddnad/DDColor](https://github.com/piddnad/DDColor). ONNX Runtime Web is loaded from jsDelivr. See the model card for its tensor contract, preprocessing, provenance, and license: https://huggingface.co/edgetools/ddcolor.

This first integration is a prototype and still needs validation across browsers, image sizes, and devices. If the model or runtime cannot load, the original experimental tone-mapping looks remain available.

## Run locally
Serve the project over localhost or open the deployed GitHub Pages site. Browser support for ONNX Runtime Web and WebAssembly is required for DDColor inference. A modern browser and a reasonably capable device are recommended.

## Privacy
The selected photograph is processed in the browser and is not uploaded by Stilltone. The model file and ONNX Runtime library are downloaded from their respective hosting/CDN services.

## Roadmap
1. Validate DDColor output quality and performance on varied historical photographs and devices.
2. Add model/runtime capability checks and a clear fallback for unsupported devices.
3. Improve memory handling and progress/error feedback for large photographs.
4. Add restoration tools and compare output quality on varied photographs.
5. Add accessible controls, tests, and deployment instructions.
6. Review model weights, dependencies, and license obligations before public release.

## License
The application code is released under the MIT License. DDColor model assets and third-party runtime dependencies retain their own licenses; see their upstream project and model card before redistribution.

Deployment setup: GitHub Pages is enabled by the repository workflow.
