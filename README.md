# Stilltone — Photo Color Lab

An open-source experiment in browser-based colorization and restoration of user-owned monochrome photographs.

## Current prototype
- Local image selection and preview (the selected photograph is not uploaded).
- Four experimental finishing looks, applied to the selected colorization result when inference has been run.
- Brightness, contrast, and hue adjustments.
- Full-resolution PNG export at the original image dimensions.
- Optional in-browser Zhang ECCV16 colorization through ONNX Runtime Web (WASM).

## Zhang ECCV16 integration (experimental)

Choose a photograph and press **Colorize with Zhang ECCV16**. On first use, the browser downloads the ECCV16 ONNX model (128,964,624 bytes, approximately 129 MB) from the clibdev/colorization GitHub release. ONNX Runtime Web is loaded from jsDelivr. The model runs locally in the browser after download; the selected photograph is not uploaded.

The ONNX model is a conversion of the pretrained ECCV16 model by Richard Zhang, Phillip Isola, and Alexei A. Efros. The upstream implementation and model are distributed under the BSD 2-Clause license. The ONNX conversion is published in [clibdev/colorization](https://github.com/clibdev/colorization/releases/tag/1.0.0). The app's code license does not replace the model's separate license; retain the upstream copyright and license notice when redistributing the model.

Inference follows the upstream demo's 256 × 256 Lab-lightness input and 2-channel Lab-chroma output. The predicted chroma is resized and combined with the original-resolution lightness channel. This is a classic colorization model: it predicts plausible colors, not verified historical colors, and may produce ambiguous or muted results.

The 129 MB model download is intentionally optional. The four finishing looks remain available without it. The first integration is experimental and needs testing across browsers, image sizes, and devices.

## Run locally
Serve the project over localhost or open the deployed GitHub Pages site. Browser support for ONNX Runtime Web and WebAssembly is required for Zhang ECCV16 inference. A modern browser and a reasonably capable device are recommended.

## Privacy
The selected photograph is processed in the browser and is not uploaded by Stilltone. The model file and ONNX Runtime library are downloaded from their respective hosting/CDN services.

## Roadmap
1. Validate Zhang ECCV16 output quality and performance on varied historical photographs and devices.
2. Add model/runtime capability checks and a clear fallback for unsupported devices.
3. Improve memory handling and progress/error feedback for large photographs.
4. Add restoration tools and compare output quality on varied photographs.
5. Add accessible controls, tests, and deployment instructions.
6. Review model weights, dependencies, and license obligations before public release.

## License
The application code is released under the MIT License. DDColor model assets and third-party runtime dependencies retain their own licenses; see their upstream project and model card before redistribution.

Deployment setup: GitHub Pages is enabled by the repository workflow.
