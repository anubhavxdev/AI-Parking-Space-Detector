# AI Parking Space Detector - Integrated Backend

A complete system for detecting whether parking spaces are occupied or empty using machine learning, with both Python Flask API and Node.js Express backend.

## Architecture

```
┌─────────────────────┐
│   Client/Frontend   │
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│  Node.js Express    │ (Port 3000)
│    Backend API      │
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│   Flask Python API  │ (Port 5000)
│  (ML Model Server)  │
└─────────────────────┘
```

## Setup Instructions

### 1. Python Environment Setup

Ensure you have the trained model saved:
```bash
# Run the notebook cell to save the model
# This will create parking_model.pkl
```

Activate the virtual environment:
```powershell
.\.venv\Scripts\Activate.ps1
```

Install Python dependencies:
```bash
pip install -r requirements.txt
```

### 2. Start Flask API Server

```bash
python app.py
```

The Flask API will run on `http://localhost:5000`

Expected output:
```
 * Running on http://0.0.0.0:5000
```

### 3. Setup Node.js Backend

In a new terminal:

```bash
npm install
```

Create a `.env` file (already provided) with:
```
PORT=3000
PYTHON_API_URL=http://localhost:5000
NODE_ENV=development
```

### 4. Start Node.js Server

```bash
npm start
```

For development with auto-reload:
```bash
npm run dev
```

The Node.js server will run on `http://localhost:3000`

## API Endpoints

### Health Check
```
GET /health
```
Returns the status of both Node.js and Python API

### Get Model Information
```
GET /api/model-info
```
Returns model type, classes, and input shape

### Single Image Prediction (Base64)
```
POST /api/predict
Content-Type: application/json

{
  "image": "base64_encoded_image_string"
}
```

Response:
```json
{
  "prediction": 1,
  "label": "OCCUPIED",
  "confidence": 2.45
}
```

### Single Image Prediction (File Upload)
```
POST /api/predict/upload
Content-Type: multipart/form-data

Form field: "image" (file)
```

### Batch Predictions
```
POST /api/predict/batch
Content-Type: application/json

{
  "images": [
    "base64_image_1",
    "base64_image_2",
    "base64_image_3"
  ]
}
```

Response:
```json
{
  "results": [
    {"prediction": 0, "label": "EMPTY", "confidence": 1.8},
    {"prediction": 1, "label": "OCCUPIED", "confidence": 2.1},
    {"prediction": 0, "label": "EMPTY", "confidence": 2.3}
  ],
  "count": 3
}
```

## Model Details

- **Type**: SGDClassifier (Scikit-learn)
- **Classes**: 0 (EMPTY), 1 (OCCUPIED)
- **Input Shape**: 64x64 RGB images
- **Test Accuracy**: ~99.4%

## File Structure

```
AI Parking Space Detector/
├── parking_detection.ipynb    # Main notebook with model training
├── parking_model.pkl          # Trained model (generated)
├── app.py                     # Flask API server
├── server.js                  # Node.js Express server
├── package.json               # Node.js dependencies
├── requirements.txt           # Python dependencies
├── .env                       # Environment variables
└── README.md                  # This file
```

## Usage Example (curl)

### Test with sample image
```bash
# Check if servers are running
curl http://localhost:3000/health

# Upload an image file
curl -X POST \
  -F "image=@path/to/parking.jpg" \
  http://localhost:3000/api/predict/upload

# Predict with base64
curl -X POST http://localhost:3000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"image":"iVBORw0KGgoAAAANS..."}'
```

## Troubleshooting

### Python API not responding
- Ensure Flask is running: `python app.py`
- Check if port 5000 is available
- Verify `parking_model.pkl` exists in the working directory

### Node.js can't reach Python API
- Check `.env` file has correct `PYTHON_API_URL`
- Ensure both servers are running
- Verify firewalls allow localhost connections

### Model not found
- Run the notebook cell to save the model
- Check that `parking_model.pkl` is in the workspace directory

## Next Steps

1. **Frontend**: Create a React/Vue web UI for image upload and visualization
2. **Database**: Add MongoDB/PostgreSQL to store prediction history
3. **Monitoring**: Add logging and metrics collection
4. **Deployment**: Package as Docker containers for cloud deployment
5. **Mobile**: Create mobile app using React Native or Flutter
