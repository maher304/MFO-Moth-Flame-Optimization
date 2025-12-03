# 🦋 MFO – Moth Flame Optimization Algorithm

This repository contains a full implementation of the **Moth Flame Optimization (MFO)** algorithm in Python.  
MFO is a nature-inspired metaheuristic optimization algorithm based on the navigation behavior of moths using **transverse orientation**.

---

## 📖 Table of Contents
1. Overview  
2. How MFO Works  
3. Features  
4. Installation  
5. Running the Code  
6. Example Results  
7. Project Structure  
8. AI Tools Used  
9. Demo Video  
10. GitHub Repository  
11. License  

---

# 🚀 1. Overview
Moth Flame Optimization (MFO) is an evolutionary computation technique inspired by how moths navigate at night by maintaining a constant angle with respect to the moon.

This algorithm is used to solve **continuous optimization problems**, including:
- Sphere function  
- Rastrigin function  
- Ackley function  

It simulates moths orbiting flames using a spiral movement pattern.

---

# 🧠 2. How MFO Works

### **1️⃣ Moths**
Represent candidate solutions in the search space.

### **2️⃣ Flames**
Represent the best solutions found so far.

### **3️⃣ Spiral Movement**
Moths move around flames using the equation:

\[
S(m, f) = d \cdot e^{b \cdot t} \cdot \cos(2\pi t) + f
\]

Where:
- \( m \) = moth position  
- \( f \) = flame position  
- \( d \) = distance between m and f  

---

# ⭐ 3. Features
✔ Full Python implementation  
✔ Works on any dimension  
✔ Flexible objective function  
✔ Convergence plot  
✔ Clean and documented code  
✔ Perfect for academic use  

---

# 🛠 4. Installation

Make sure Python 3.8+ is installed.

Install dependencies:

```bash
pip install numpy matplotlib
