# 🦺 Smart Factory PPE Detection System

## 📌 Overview

The Smart Factory PPE Detection System is an AI-powered computer vision application designed to improve workplace safety by automatically detecting whether workers are wearing the required Personal Protective Equipment (PPE), such as helmets and safety vests.

The application uses a YOLO-based object detection model for helmet detection and image processing techniques for vest detection. It is containerized using Docker, deployed on Kubernetes (Minikube), monitored using Prometheus, and visualized through Grafana dashboards.

---

# 🚀 Features

* AI-based PPE detection using YOLO
* Helmet detection in uploaded images
* Safety vest detection using image processing
* Interactive Streamlit web interface
* Docker containerization
* Kubernetes deployment using Minikube
* Real-time monitoring using Prometheus
* Grafana dashboards for visualization
* Self-healing deployment through Kubernetes

---

# 🛠️ Tech Stack

### AI & Computer Vision

* Python
* YOLO (Ultralytics)
* OpenCV
* NumPy

### Frontend

* Streamlit

### DevOps & Monitoring

* Docker
* Kubernetes (Minikube)
* Helm
* Prometheus
* Grafana

---

# 📂 Project Structure

```
smart_factory_ppe/
│
├── app/                    # Streamlit application
├── utils/                  # Detection logic
├── models/                 # YOLO models
├── deployment.yaml         # Kubernetes Deployment
├── service.yaml            # Kubernetes Service
├── prometheus.yaml         # Prometheus configuration
├── metrics-service.yaml    # Metrics Service
├── Dockerfile
├── requirements.txt
└── README.md
```

---

# ⚙️ System Workflow

1. User uploads an image using the Streamlit application.
2. YOLO detects workers and safety helmets.
3. Image processing identifies safety vest usage.
4. Safety violations are displayed on the interface.
5. Custom metrics are exposed through the `/metrics` endpoint.
6. Prometheus collects application metrics.
7. Grafana visualizes metrics using interactive dashboards.

---

# 📊 Monitoring Metrics

The application exposes custom Prometheus metrics such as:

* `app_requests_total`
* `violations_total`

System metrics include:

* CPU Usage
* Memory Usage
* Kubernetes Pod Status

---

# 🐳 Docker

Build Docker Image

```bash
docker build -t ppe-app .
```

Run Container

```bash
docker run -p 8501:8501 ppe-app
```

---

# ☸️ Kubernetes Deployment

Deploy the application

```bash
kubectl apply -f deployment.yaml
kubectl apply -f service.yaml
kubectl apply -f prometheus.yaml
kubectl apply -f metrics-service.yaml
```

Check resources

```bash
kubectl get pods
kubectl get services
```

---

# 📈 Access the Application

Streamlit Application

```bash
minikube service ppe-service
```

Prometheus

```bash
minikube service prometheus-service
```

Grafana

```bash
minikube service prometheus-grafana
```

---

# 📸 Dashboard

Grafana provides dashboards for monitoring:

* Total Requests
* Safety Violations
* Memory Usage
* CPU Usage
* Kubernetes Resources

---

# 🎯 Future Enhancements

* Live CCTV video monitoring
* Cloud deployment (AWS EKS, Azure AKS, Google GKE)
* Email/Slack alert notifications
* Persistent storage
* CI/CD using GitHub Actions
* Advanced PPE detection models

---

# 👨‍💻 Author

**Varaprasad Suddala**

Computer Science Engineer | AI & Machine Learning | DevOps | Cloud Computing
