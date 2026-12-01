# Car Damage Inspector (web)

Browser version of car-damage-mobile. Open the link on any phone, take photos,
the AI runs inside the phone's browser, and the report/PDF is made on the phone.
First visit downloads the AI models (~105 MB); after that it works offline.

Before publishing, copy the two models from the mobile project:
  models/damage.onnx  <- car-damage-mobile/assets/models/damage.onnx
  models/parts.onnx   <- car-damage-mobile/assets/models/parts.onnx

Host the folder on any HTTPS static host (GitHub Pages works for free).
