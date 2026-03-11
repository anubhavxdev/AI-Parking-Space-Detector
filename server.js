/**
 * Node.js Express Backend for Parking Space Detection
 * Communicates with Python Flask API and serves REST endpoints
 */

const express = require('express');
const cors = require('cors');
const multer = require('multer');
const axios = require('axios');
const path = require('path');
const fs = require('fs');
const baseImg = require('base64-img');
require('dotenv').config();

const app = express();
const PORT = process.env.PORT || 3000;
const PYTHON_API_URL = process.env.PYTHON_API_URL || 'http://localhost:5000';

// Middleware
app.use(cors());
app.use(express.json({ limit: '50mb' }));
app.use(express.urlencoded({ limit: '50mb', extended: true }));

// Setup multer for file uploads
const upload = multer({
  dest: 'uploads/',
  fileFilter: (req, file, cb) => {
    const allowedTypes = /jpeg|jpg|png|gif/;
    const extname = allowedTypes.test(path.extname(file.originalname).toLowerCase());
    const mimetype = allowedTypes.test(file.mimetype);
    
    if (mimetype && extname) {
      return cb(null, true);
    } else {
      cb(new Error('Only image files are allowed (jpeg, jpg, png, gif)'));
    }
  }
});

// Health check endpoints
app.get('/health', async (req, res) => {
  try {
    const pythonHealth = await axios.get(`${PYTHON_API_URL}/health`);
    res.json({
      status: 'healthy',
      nodejs: 'ok',
      python_api: pythonHealth.data
    });
  } catch (error) {
    res.status(503).json({
      status: 'unhealthy',
      nodejs: 'ok',
      python_api: 'unavailable',
      error: error.message
    });
  }
});

// Get model info
app.get('/api/model-info', async (req, res) => {
  try {
    const response = await axios.get(`${PYTHON_API_URL}/info`);
    res.json(response.data);
  } catch (error) {
    res.status(500).json({ error: error.message });
  }
});

// Predict from base64 image
app.post('/api/predict', async (req, res) => {
  try {
    const { image } = req.body;

    if (!image) {
      return res.status(400).json({ error: 'No image provided' });
    }

    // Forward to Python API
    const response = await axios.post(
      `${PYTHON_API_URL}/predict`,
      { image },
      { headers: { 'Content-Type': 'application/json' } }
    );

    res.json(response.data);
  } catch (error) {
    res.status(500).json({ error: error.message });
  }
});

// Predict from file upload
app.post('/api/predict/upload', upload.single('image'), async (req, res) => {
  try {
    if (!req.file) {
      return res.status(400).json({ error: 'No image file provided' });
    }

    // Read file and convert to base64
    const filePath = req.file.path;
    const imageBuffer = fs.readFileSync(filePath);
    const base64Image = imageBuffer.toString('base64');

    // Forward to Python API
    const response = await axios.post(
      `${PYTHON_API_URL}/predict`,
      { image: base64Image },
      { headers: { 'Content-Type': 'application/json' } }
    );

    // Clean up uploaded file
    fs.unlinkSync(filePath);

    res.json(response.data);
  } catch (error) {
    res.status(500).json({ error: error.message });
  }
});

// Batch predict from multiple base64 images
app.post('/api/predict/batch', async (req, res) => {
  try {
    const { images } = req.body;

    if (!images || !Array.isArray(images)) {
      return res.status(400).json({ error: 'images must be an array' });
    }

    const predictions = await Promise.all(
      images.map(async (image) => {
        try {
          const response = await axios.post(
            `${PYTHON_API_URL}/predict`,
            { image },
            { headers: { 'Content-Type': 'application/json' } }
          );
          return response.data;
        } catch (error) {
          return { error: error.message };
        }
      })
    );

    res.json({ results: predictions, count: predictions.length });
  } catch (error) {
    res.status(500).json({ error: error.message });
  }
});

// Serve static files (optional - for serving a web UI)
app.use(express.static('public'));

// Root endpoint with API documentation
app.get('/', (req, res) => {
  res.json({
    name: 'Parking Space Detector API',
    version: '1.0.0',
    endpoints: {
      health: 'GET /health',
      modelInfo: 'GET /api/model-info',
      predict: {
        single: 'POST /api/predict (Base64 image in JSON)',
        upload: 'POST /api/predict/upload (File upload)',
        batch: 'POST /api/predict/batch (Multiple base64 images)'
      }
    },
    examples: {
      predict: {
        url: 'POST /api/predict',
        body: '{"image": "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="}'
      },
      upload: 'POST /api/predict/upload - multipart form data with "image" field'
    }
  });
});

// Error handling middleware
app.use((err, req, res, next) => {
  console.error(err);
  res.status(500).json({ error: err.message });
});

// Start server
app.listen(PORT, () => {
  console.log(`Node.js backend running on http://localhost:${PORT}`);
  console.log(`Python API expected at ${PYTHON_API_URL}`);
});
