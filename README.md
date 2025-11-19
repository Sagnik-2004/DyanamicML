📘 Dynamic Client-Aware Machine Learning Model Selection in Client–Server Architectures
=======================================================================================

This project presents a hybrid client–server framework where the **server dynamically selects a machine learning model** based on the **client’s computational capability**, estimated using CPU/GPU specifications and FLOPs. The selected model is executed locally on the client, enabling **efficient, scalable, and hardware-adaptive ML computation** without overloading low-resource devices.

---

🌐 System Overview
------------------

The architecture consists of three main components:

### **1. Server (Nsrve.py)**

- Receives system specifications from the client (CPU, GPU, frequency, vector instructions).
- Estimates client FLOPs using AVX/SSE instruction support and theoretical GPU TFLOPs.
- Selects the most appropriate ML model based on:
  - Required FLOPs  
  - Estimated runtime  
  - Accuracy  
  - Efficiency ratio (FLOPs/second)
- Sends only the **model ID** back to the client.

---

### **2. Client (Nclnt.py)**

- Collects hardware details using psutil, cpuinfo, and GPUtil.
- Sends system information to the server.
- Receives the chosen model ID.
- Executes the corresponding ML pipeline using **NLow.py**, ensuring local computation.

---

### **3. Local ML Engine (NLow.py)**

Runs the full machine learning workflow:

- Data loading and preprocessing  
- Outlier removal (Isolation Forest)  
- SMOTE oversampling  
- Feature selection  
- Grid-search-based Logistic Regression  
- Leave-One-Out cross-validation  
- Performance metrics (Accuracy, Log Loss, Precision, Recall, F1)  
- Execution time and FLOPs estimation  

This script ensures that clients use a model aligned with their hardware capability.

---

📌 Use Cases
------------

- Hardware-aware deployment of ML models  
- Edge-device machine learning  
- Dynamic model scheduling in distributed systems  
- Research on efficient computing for heterogeneous clients  
- FLOP-based computational fairness  

---

📚 Research Context
-------------------

This project supports the study:

**_Dynamic Client-Aware Machine Learning Model Selection in Client–Server Architectures_**

Research themes include:

- Device profiling  
- Computation-aware ML scheduling  
- FLOPs as a universal computational metric  
- Local inference on client machines  
- Adaptive model execution  
