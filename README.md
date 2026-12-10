# PRISM – An Ensemble ConvNeXt-Based Framework for Handwriting-Based Dyslexia Screening

**PRISM** is an experimental AI-powered handwriting screening platform that analyzes handwritten samples using a **Five-Fold ConvNeXt-Tiny Ensemble with Attention-Based Multiple Instance Learning (Attention MIL)**.

The system combines deep learning, ensemble prediction, and Explainable AI techniques to identify handwriting patterns associated with potential dyslexia-related indicators.

Unlike conventional single-model classification systems, PRISM uses multiple independently trained models to generate an ensemble screening score, estimate prediction variability, and visualize handwriting regions contributing to the model's output.

> **Important:** PRISM is an experimental screening tool intended to support preliminary screening and professional review. It is not a diagnostic system and cannot replace formal assessment by qualified professionals.

---

## ✨ Key Features

- **Five-Fold Deep Learning Ensemble:** Combines five independently trained ConvNeXt-Tiny models for ensemble screening predictions.
- **Attention-Based Multiple Instance Learning:** Analyzes multiple handwriting patches and learns which regions contribute more significantly to the final prediction.
- **Ensemble Uncertainty Estimation:** Examines prediction variation across individual model folds.
- **Explainable AI:** Integrates Grad-CAM and Integrated Gradients to visualize model-relevant handwriting regions.
- **Page-Level Handwriting Analysis:** Processes handwriting samples using overlapping image patches.
- **Interactive Web Application:** Provides user authentication, handwriting uploads, screening results, and history management.
- **Screening Reports:** Supports report generation through the backend.
- **Secure Authentication:** Integrates Supabase Authentication and user-specific data access policies.
- **Web-Based Access:** Provides a browser-based interface hosted through Vercel.

---

## 🧠 System Architecture

PRISM follows a modular architecture consisting of four major layers:

1. **Presentation Layer:** Handles user interaction, authentication, handwriting uploads, and result visualization.
2. **Backend API Layer:** Manages requests, validates user sessions, and communicates with the screening engine.
3. **AI Processing Layer:** Performs image preprocessing, patch extraction, feature extraction, attention aggregation, and ensemble prediction.
4. **Data and Reporting Layer:** Handles user profiles, screening history, database operations, and report generation.

### High-Level Architecture

```mermaid
flowchart TB
    U["User"]

    subgraph FRONTEND["Presentation Layer"]
        UI["PRISM Web Application<br/>HTML • CSS • JavaScript • Vite"]
        AUTH["Supabase Authentication"]
        UPLOAD["Handwriting Upload"]
        RESULT["Screening Results & Visualization"]
    end

    subgraph BACKEND["Backend Layer"]
        API["FastAPI REST API"]
        VALIDATE["Request & Image Validation"]
        ENGINE["Screening Engine"]
    end

    subgraph AI["AI Processing Layer"]
        PRE["Image Preprocessing<br/>Grayscale • Normalization • Enhancement"]
        PATCH["Overlapping Patch Extraction"]

        subgraph ENSEMBLE["Five-Fold ConvNeXt-Tiny Ensemble"]
            F1["Fold 1<br/>ConvNeXt + Attention MIL"]
            F2["Fold 2<br/>ConvNeXt + Attention MIL"]
            F3["Fold 3<br/>ConvNeXt + Attention MIL"]
            F4["Fold 4<br/>ConvNeXt + Attention MIL"]
            F5["Fold 5<br/>ConvNeXt + Attention MIL"]
        end

        AGG["Ensemble Aggregation"]
        XAI["Explainable AI<br/>Grad-CAM & Integrated Gradients"]
    end

    subgraph DATA["Data & Reporting Layer"]
        DB["Supabase PostgreSQL"]
        PDF["Screening Report Generation"]
    end

    U --> UI
    UI --> AUTH
    UI --> UPLOAD
    UPLOAD --> API
    API --> VALIDATE
    VALIDATE --> ENGINE
    ENGINE --> PRE
    PRE --> PATCH

    PATCH --> F1
    PATCH --> F2
    PATCH --> F3
    PATCH --> F4
    PATCH --> F5

    F1 --> AGG
    F2 --> AGG
    F3 --> AGG
    F4 --> AGG
    F5 --> AGG

    AGG --> XAI
    XAI --> API
    API --> RESULT
    RESULT --> UI

    API <--> DB
    API --> PDF
    PDF --> UI
```

---

## 🔬 Deep Learning Architecture

The core of PRISM is a patch-based ensemble architecture built around ConvNeXt-Tiny and Attention-Based Multiple Instance Learning.

### 1. Image Preprocessing

The uploaded handwriting specimen passes through a preprocessing pipeline before entering the neural network.

The major preprocessing operations include:

- Conversion of the input image into grayscale.
- Image normalization.
- Horizontal ruling-line removal.
- Image clarity enhancement.
- Padding to a standardized resolution of **512 × 512 pixels**.

This produces a standardized representation of the handwriting sample.

### 2. Patch Extraction

Instead of processing the entire page as a single feature representation, PRISM divides the normalized handwriting image into overlapping patches.

- Input image: 512 × 512 pixels.
- Patch size: 224 × 224 pixels.
- Number of patches: 9 for the standard input.

Overlapping patches allow the model to examine different handwriting regions while retaining spatial coverage.

### 3. ConvNeXt-Tiny Feature Extraction

Each patch is independently passed through a ConvNeXt-Tiny feature extractor.

The feature extractor converts each handwriting patch into a **768-dimensional feature representation**.

These representations encode learned visual characteristics of handwriting, which are subsequently processed by the attention mechanism.

### 4. Attention-Based Multiple Instance Learning (Attention MIL)

Attention MIL operates on the feature vectors generated from the individual patches.

It learns an attention weight for each patch, assigning different importance to different handwriting regions.

The weighted patch features are aggregated into a single page-level feature representation.

This allows the network to focus more strongly on informative handwriting regions rather than treating every patch equally.

### 5. Five-Fold Ensemble Learning

PRISM uses five independently trained models.

Each fold contains its own trained model components and independently evaluates the same handwriting sample.

Their individual prediction probabilities are aggregated using mean-based ensemble averaging.

The ensemble score is calculated as:

\[
P_{\text{ensemble}} =
\frac{1}{5}\sum_{i=1}^{5}P_i
\]

Where:

- \(P_i\) represents the prediction probability from an individual fold.
- \(P_{\text{ensemble}}\) represents the final ensemble probability.

The experimental screening threshold is **0.50**.

The variation between individual fold predictions is also examined to estimate prediction uncertainty.

### Model Workflow

```mermaid
flowchart TD
    A["Handwriting Image"] --> B["Image Preprocessing"]
    B --> C["512 × 512 Standardization"]
    C --> D["Nine Overlapping Patches"]
    D --> E["ConvNeXt-Tiny Feature Extraction"]
    E --> F["768-Dimensional Patch Features"]
    F --> G["Attention-Based MIL"]
    G --> H["Five Independent Fold Models"]
    H --> I["Mean Ensemble Prediction"]
    I --> J["0.50 Screening Threshold"]
    I --> K["Prediction Variation"]
    J --> L["Screening Result"]
    K --> L
```

---

## 🔍 Explainable AI (XAI)

PRISM incorporates explainability techniques to make the model's behavior more interpretable.

### 1. Grad-CAM (Gradient-weighted Class Activation Mapping)

Grad-CAM generates visual heatmaps highlighting image regions that contribute to the model's output.

It helps users understand which handwriting regions are influential in the model's prediction.

### 2. Integrated Gradients

Integrated Gradients estimates the contribution of input pixels by comparing the original handwriting image against a baseline.

It provides pixel-level attribution that helps visualize regions influencing the model's output.

These explanations describe model behavior and should not be interpreted as clinically established handwriting abnormalities.

---

## 🔄 Complete Application Workflow

The application follows the workflow below:

**Step 1 – User Authentication**

Users create an account or sign in through Supabase Authentication.

**Step 2 – Handwriting Upload**

The user uploads a handwriting specimen through the PRISM web interface.

**Step 3 – Request Validation**

The frontend sends the image to the FastAPI backend with the authenticated user's bearer token.

The backend validates the session and uploaded image.

**Step 4 – Image Preprocessing**

The image is converted into a standardized representation.

**Step 5 – Patch Extraction**

The processed image is divided into nine overlapping patches.

**Step 6 – Model Evaluation**

The ConvNeXt-Tiny feature extractors process the patches and generate feature representations.

**Step 7 – Attention Aggregation**

Attention MIL assigns weights to the patch features and generates a page-level representation.

**Step 8 – Ensemble Prediction**

The five model predictions are aggregated to calculate the final screening score and prediction variation.

**Step 9 – Explainability Generation**

Grad-CAM and Integrated Gradients provide visual explanations of the model's output.

**Step 10 – Result and History Management**

The frontend displays screening results. Users can save screening records and access their screening history.

---

## 🛠️ Technology Stack

| Component | Technologies |
|---|---|
| Frontend | HTML, CSS, JavaScript |
| Frontend Build Tool | Vite |
| Backend | Python, FastAPI |
| Deep Learning | PyTorch |
| Feature Extraction | ConvNeXt-Tiny |
| Alternative Backbone | ResNet-50 |
| Attention Mechanism | Attention-Based MIL |
| Image Processing | OpenCV, Pillow, NumPy |
| Explainable AI | Grad-CAM, Integrated Gradients |
| Database | Supabase PostgreSQL |
| Authentication | Supabase Auth |
| API Server | Uvicorn |
| Frontend Hosting | Vercel |
| Backend Exposure | Tailscale Funnel |
| Version Control | Git and GitHub |

---

## 📂 Project Structure

```text
PRISM/
│
├── frontend-new/
│   ├── src/
│   ├── public/
│   ├── package.json
│   └── README.md
│
├── frontend/
│   └── Legacy frontend
│
├── src/
│   ├── api.py
│   ├── auth.py
│   ├── config.py
│   ├── screening_engine.py
│   └── download_weights.py
│
├── outputs/
│   └── checkpoints/
│       ├── convnext_fold0_best.pt
│       ├── convnext_fold1_best.pt
│       ├── convnext_fold2_best.pt
│       ├── convnext_fold3_best.pt
│       └── convnext_fold4_best.pt
│
├── supabase/
│   └── schema.sql
│
├── requirements.txt
└── .gitignore
```

*Note: Model checkpoints are downloaded separately and are not committed to the GitHub repository.*

---

## ⚙️ Installation and Setup

### Prerequisites

- Python and a compatible PyTorch installation.
- Node.js and npm.
- Git.
- A Supabase project.
- Trained model checkpoints.

### 1. Clone the Repository

```bash
git clone https://github.com/santhoshkmr03/PRISM.git
cd PRISM
```

### 2. Create Python Virtual Environment

```bash
python -m venv .venv
```

Activate the environment on Windows:

```cmd
.venv\Scripts\activate
```

### 3. Install Backend Dependencies

```bash
pip install -r requirements.txt
```

### 4. Download Model Checkpoints

Run the checkpoint download script:

```bash
python -m src.download_weights
```

Ensure the five model checkpoint files are available inside:

```text
outputs/checkpoints/
```

### 5. Configure Supabase

Create a Supabase project and configure the following environment variables in your backend terminal:

```cmd
set "SUPABASE_URL=YOUR_SUPABASE_PROJECT_URL"
set "SUPABASE_PUBLISHABLE_KEY=YOUR_SUPABASE_PUBLISHABLE_KEY"
set "FRONTEND_URL=http://localhost:5173"
```

Apply the database schema using:

```text
supabase/schema.sql
```

### 6. Start the Backend

From the repository root:

```bash
uvicorn src.api:app --reload --host 127.0.0.1 --port 8000
```

Backend API documentation:

```text
http://127.0.0.1:8000/docs
```

### 7. Start the Frontend

Open another terminal:

```bash
cd frontend-new
npm install
```

Configure the frontend environment file `.env`:

```env
VITE_API_URL=http://127.0.0.1:8000
VITE_SITE_URL=http://localhost:5173
VITE_REQUEST_TIMEOUT_MS=600000

VITE_SUPABASE_URL=YOUR_SUPABASE_PROJECT_URL
VITE_SUPABASE_ANON_KEY=YOUR_SUPABASE_PUBLISHABLE_KEY
```

Start the frontend:

```bash
npm run dev
```

Open:

```text
http://localhost:5173
```

---

## 🔗 Backend API Endpoints

The FastAPI application exposes the following main endpoints:

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Checks backend health. |
| GET | `/docs` | Interactive API documentation. |
| POST | `/api/v1/screen` | Processes a handwriting screening request. |
| POST | `/api/v1/report` | Screening report endpoint. |

All protected screening requests require a valid Supabase authentication token.

For complete request and response details, refer to the FastAPI Swagger documentation at `/docs`.

---

## 📊 Model Training and Evaluation

The project uses independently trained model folds to support ensemble-based screening.

The inference pipeline includes:

1. Handwriting dataset preparation.
2. Image preprocessing.
3. Patch extraction.
4. ConvNeXt-Tiny feature extraction.
5. Attention-Based MIL aggregation.
6. Five-fold model prediction.
7. Mean-based ensemble aggregation.
8. Prediction variation analysis.
9. Explainability generation.

The trained checkpoints are used by the FastAPI inference engine.

---

## 🔐 Security and Data Privacy

PRISM integrates Supabase Authentication and PostgreSQL Row Level Security.

- Authenticated API requests are validated using Supabase.
- Screening records are protected through user-specific database policies.
- Users can access their own screening records.
- Supabase secret and service-role keys must never be exposed in frontend environment variables.
- Environment files and sensitive credentials must not be committed to GitHub.

---

## 🚀 Deployment Architecture

The current demonstration deployment uses a hybrid architecture.

```mermaid
flowchart LR
    USER["Remote User"] --> V["Vercel Frontend"]
    V --> SB["Supabase Authentication & Database"]
    V --> TS["Tailscale Funnel"]
    TS --> LAPTOP["Developer Laptop"]
    LAPTOP --> API["FastAPI Backend"]
    API --> ML["PyTorch Screening Models"]
    API --> SB
```

### Deployment Components

- **Vercel:** Hosts the frontend application.
- **Supabase:** Provides authentication and database services.
- **Tailscale Funnel:** Exposes the locally running backend through an HTTPS endpoint.
- **Developer Laptop:** Runs FastAPI and the deep learning inference pipeline.

### Deployment Limitation

The frontend and Supabase are hosted independently, but the ML backend currently runs on the developer's laptop.

Therefore, screening functionality is available only while the laptop is powered on, connected to the internet, and running both the backend and Tailscale Funnel.

This is a cost-conscious demonstration deployment rather than an always-on production backend.

---

## ⚠️ Limitations

- The experimental dataset is relatively small.
- Handwriting alone cannot establish a clinical diagnosis of dyslexia.
- Model predictions may vary depending on handwriting quality and image conditions.
- Generalization to unseen populations requires further validation.
- Backend availability depends on the developer's laptop and internet connection.

---

## 🔮 Future Scope

Potential future enhancements include:

- Expanding and diversifying the handwriting dataset.
- Improving model generalization across different writing styles.
- Exploring additional deep learning architectures.
- Improving prediction calibration and uncertainty estimation.
- Optimizing inference speed and memory consumption.
- Enhancing explainability and visualization capabilities.
- Conducting external validation with qualified domain professionals.
- Deploying the backend on dedicated cloud infrastructure.

---

## ⚖️ Disclaimer

PRISM is an experimental research and screening platform designed to explore handwriting-based indicators associated with dyslexia.

The predictions, scores, and visualizations are generated by machine learning models and should not be interpreted as medical or educational diagnoses.

A qualified professional must conduct formal assessments before any diagnostic or intervention-related decisions.

---

## 👨‍💻 Project Information

**Project:** PRISM – An Ensemble ConvNeXt-Based Framework for Handwriting-Based Dyslexia Screening

**Institution:** Neil Gogte Institute of Technology

**Project Category:** Artificial Intelligence / Machine Learning / Deep Learning

**Repository:** [santhoshkmr03/PRISM](https://github.com/santhoshkmr03/PRISM)

**Live Application:** [PRISM Web Application](https://prism-seven-lac.vercel.app/)

---

⭐ If you find this project interesting, consider giving the repository a star!

**PRISM — Exploring Explainable AI for Handwriting-Based Dyslexia Screening.**
