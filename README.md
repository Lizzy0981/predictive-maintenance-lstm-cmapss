# 🛠️✈️ Mantenimiento Predictivo con LSTM · NASA C-MAPSS FD001

> *"Un motor no avisa cuando va a fallar; sus sensores sí."* 🔧

[![ORCID](https://img.shields.io/badge/ORCID-0009--0009--0274--5624-A6CE39?style=for-the-badge&logo=orcid&logoColor=white)](https://orcid.org/0009-0009-0274-5624)
[![RMSE](https://img.shields.io/badge/RMSE_LSTM-13.37_ciclos-blue?style=for-the-badge&logo=pytorch)](results/metrics.json)
[![Recall](https://img.shields.io/badge/Recall_alerta-0.96-success?style=for-the-badge)](results/metrics.json)
[![Tests](https://img.shields.io/badge/Pruebas-12_pasan-2EA44F?style=for-the-badge&logo=pytest&logoColor=white)](tests/)
[![Data](https://img.shields.io/badge/Datos-NASA_C--MAPSS_FD001-orange?style=for-the-badge&logo=nasa)](#-fuente-de-los-datos--data-source)
[![Languages](https://img.shields.io/badge/Docs-ES_%2B_EN-purple?style=for-the-badge&logo=googletranslate)](#-english)
[![License](https://img.shields.io/badge/Código-MIT-yellow?style=for-the-badge)](LICENSE)
[![Docs](https://img.shields.io/badge/Docs-CC_BY--NC_4.0-lightgrey?style=for-the-badge&logo=creativecommons)](LICENSE)

Pipeline de aprendizaje automático que predice la **vida útil restante (RUL, *Remaining Useful Life*)** de motores de turbina a partir de sensores. Entrena una **LSTM** en PyTorch, optimiza hiperparámetros con **Grid Search**, la compara con un modelo base y explica qué sensores pesan más con **SHAP**. En 100 motores de prueba logra un **RMSE de 13.37 ciclos** y detecta **96 %** de los motores en riesgo.

*A machine-learning pipeline that predicts the Remaining Useful Life (RUL) of turbofan engines from sensor data: PyTorch LSTM, Grid Search, baseline comparison and SHAP explainability.*

🌐 **Página de resultados:** https://lizzy0981.github.io/predictive-maintenance-lstm-cmapss/

---

## 📱 Vista Previa 📱

```
🛠️ ┌──────────────────────────────────────────────────────────────────┐ 🛠️
✈️ │      MANTENIMIENTO PREDICTIVO · LSTM · NASA C-MAPSS FD001        │ ✈️
🧠 │                Díaz Familia (2026) · v1.0.0                      │ 🧠
📊 │                                                                  │ 📊
🔧 │  RMSE 13.37 · MAE 10.02 · Puntaje NASA 320.42 (100 motores)      │ 🔧
🚨 │  Alerta RUL ≤ 30 ciclos → Precisión 0.923 · Recall 0.960         │ 🚨
🔍 │  Grid Search 8 combinaciones · SHAP por sensor · 12 pruebas      │ 🔍
🌈 └──────────────────────────────────────────────────────────────────┘ 🌈
```

---

## ❓ ¿Qué es?

Un proyecto reproducible (semilla 42) que estima cuántos ciclos de operación le quedan a un motor antes de fallar. Resuelve un problema de **regresión sobre series de tiempo multivariadas**.

## 🌱 Origen

Los datos vienen del simulador **C-MAPSS** de la NASA. El subconjunto **FD001** tiene 100 motores de entrenamiento (serie completa hasta la falla) y 100 de prueba (serie cortada antes de la falla, con su RUL real aparte), con una condición de operación y un modo de falla (Saxena et al., 2008).

## 🎯 ¿Para qué sirve?

Para pasar del mantenimiento **correctivo** (reparar tras la falla) o **preventivo fijo** (cambiar piezas por calendario) al **predictivo**: intervenir cuando los datos indican que el motor se acerca al final de su vida útil.

## ⚙️ ¿Cómo se utiliza?

```bash
git clone https://github.com/Lizzy0981/predictive-maintenance-lstm-cmapss
cd predictive-maintenance-lstm-cmapss
pip install -e ".[dev]"

python scripts/download_data.py                                          # descarga y valida FD001
python -m predictive_maintenance.pipeline --data-dir data --out results  # ~90 s en CPU
python -m predictive_maintenance.pipeline --data-dir data --out results --quick   # prueba rápida
pytest -q                                                                # 12 pruebas, sin descargar datos
```

---

## 🧩 Metodología

| Paso | Qué hace | Concepto |
|---|---|---|
| 1️⃣ | Elimina sensores constantes (quedan 15 de 21), limita la RUL a 125 y normaliza con estadísticas **solo del entrenamiento** | Preparación de datos |
| 2️⃣ | Divide por **motor**, no por filas, para evitar fuga de información | Validación correcta |
| 3️⃣ | LSTM sobre ventanas de 30 ciclos | LSTM frente a RNN simple |
| 4️⃣ | Grid Search: 2 × 2 × 2 = 8 combinaciones (`hidden_size`, `num_layers`, `lr`) | Ajuste de hiperparámetros |
| 5️⃣ | Evaluación **intrínseca** (RMSE, MAE, puntaje NASA) y **extrínseca** (alerta de mantenimiento) | Evaluación intrínseca vs. extrínseca |
| 6️⃣ | SHAP por sensor | IA explicable (XAI) |

## 📊 Resultados reales (100 motores de prueba)

| Modelo | RMSE ↓ | MAE ↓ | Puntaje NASA ↓ |
|---|---:|---:|---:|
| **LSTM** | **13.37** | **10.02** | **320.42** |
| Gradient Boosting (base) | 14.68 | 10.90 | 434.48 |

**Evaluación extrínseca** (alerta cuando la RUL predicha es ≤ 30 ciclos):

| Modelo | Precisión | Recall | F1 |
|---|---:|---:|---:|
| **LSTM** | 0.923 | **0.960** | **0.941** |
| Gradient Boosting (base) | **0.952** | 0.800 | 0.870 |

```text
Mejor configuración (Grid Search): hidden_size=32 · num_layers=1 · lr=0.003
Tabla completa: results/grid_search.csv
Sensores más influyentes (SHAP): s12, s11, s7, s4, s13   →  results/sensor_importance.csv
```

**Lectura técnica.** El LSTM tiene menor error en las tres métricas intrínsecas. Como alerta detecta 96 % de los motores en riesgo frente a 80 % del modelo base, con algo menos de precisión. En mantenimiento suele costar más una falla no detectada que una revisión innecesaria, por eso el recall pesa aquí.

![Predicción de RUL](results/rul_prediccion.png)

![Importancia SHAP](results/shap_sensores.png)

### ⚠️ Límites
- Una sola ejecución con semilla 42: no se reportan intervalos de confianza.
- FD001 es **simulado**; los resultados no se extrapolan a motores reales ni a FD002–FD004.
- El puntaje NASA penaliza más las predicciones tardías que las tempranas (Saxena et al., 2008).
- La RUL se limita a 125 ciclos (convención habitual); la métrica usa la RUL real limitada igual.

## 📥 Fuente de los datos / Data source

```text
Original : Turbofan Engine Degradation Simulation Data Set
           NASA Ames Prognostics Data Repository (Saxena & Goebel, 2008)
Usado aquí: copia pública en GitHub (edwardzjl/CMAPSSData), porque los servidores
            de la NASA no estaban disponibles desde el entorno de trabajo.
Validación: scripts/download_data.py comprueba 26 columnas, 100 motores de
            entrenamiento, 100 de prueba y 100 valores de RUL.
```

Los datos **no** se incluyen en el repositorio (`.gitignore`). Para uso oficial, descárgalos desde la NASA y colócalos en `data/`.

## 🗂️ Estructura del repositorio

```
predictive-maintenance-lstm-cmapss/
├── 📄 README.md · LICENSE · CITATION.cff · pyproject.toml
├── 🌐 index.html · vercel.json            # página de resultados (Pages y Vercel)
├── 🧠 src/predictive_maintenance/         # data · model · train · tune · evaluate · explain · pipeline
├── 🧪 tests/                              # 12 pruebas con datos sintéticos
├── 📥 scripts/download_data.py            # descarga y valida FD001
├── 📊 results/                            # métricas, tablas y gráficos de la ejecución completa
└── ⚙️ .github/workflows/                  # tests.yml · deploy.yml
```

## 📖 Cómo citar

Este repositorio incluye [`CITATION.cff`](CITATION.cff) (botón "Cite this repository" de GitHub).

**APA:**
> Díaz Familia, E. (2026). *Predictive maintenance with LSTM on NASA C-MAPSS FD001* (v1.0.0) [Software]. https://github.com/Lizzy0981/predictive-maintenance-lstm-cmapss

## 📚 Referencias (APA 7)

- Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation, 9*(8), 1735–1780. https://doi.org/10.1162/neco.1997.9.8.1735
- Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. En *Advances in Neural Information Processing Systems 30* (pp. 4765–4774). https://arxiv.org/abs/1705.07874
- Saxena, A., & Goebel, K. (2008). *Turbofan engine degradation simulation data set* [Conjunto de datos]. NASA Ames Prognostics Data Repository, NASA Ames Research Center.
- Saxena, A., Goebel, K., Simon, D., & Eklund, N. (2008). Damage propagation modeling for aircraft engine run-to-failure simulation. En *2008 International Conference on Prognostics and Health Management*. IEEE. https://doi.org/10.1109/PHM.2008.4711414

## 🗺️ Roadmap

### ✅ **Completado — v1.0.0**
- [x] 🧠 LSTM con ventanas de 30 ciclos y parada temprana
- [x] 🔎 Grid Search de 8 combinaciones
- [x] 📊 Evaluación intrínseca y extrínseca frente a un modelo base
- [x] 🔍 Explicabilidad con SHAP
- [x] 🧪 12 pruebas automatizadas y despliegue automático

### 🔜 **Próximos pasos**
- [ ] 📈 Repetir con varias semillas y reportar intervalos de confianza
- [ ] 🛰️ Extender a FD002–FD004 (varias condiciones de operación)

---

## 👩‍💻 Autora

**🌿 Elizabeth Díaz Familia** — *Sustainable AI Scientist · AI Data Scientist · Sustainable Intelligence & BI*

### 🔗 **Conecta conmigo**
- 🆔 **ORCID**: [0009-0009-0274-5624](https://orcid.org/0009-0009-0274-5624)
- 🌐 **Portfolio**: [lizzy0981.github.io](https://lizzy0981.github.io)
- 💼 **LinkedIn**: [linkedin.com/in/eli-familia/](https://linkedin.com/in/eli-familia/)
- 🐱 **GitHub**: [github.com/Lizzy0981](https://github.com/Lizzy0981)
- 📧 **Email**: lizzyfamilia@gmail.com

### 💼 **Especialidades**
```python
🌱 Sustainable AI          # Green Computing, AI Impact
📊 Data Science            # Python, ML, PyTorch, scikit-learn, SHAP
💼 Business Intelligence   # Dashboards interactivos, análisis predictivo
💰 Financial Risk AI       # Modelos de riesgo, predicciones financieras
☁️ Cloud Computing         # OCI (certificada), APIs, deployment automático
🌍 Multilingual Systems    # ES/EN, RTL/LTR, CJK
```

## 🙏 Agradecimientos

- 🛰️ **Saxena et al.** (PHM 2008) — modelo de propagación de daño y datos C-MAPSS
- 🧠 **Hochreiter & Schmidhuber** (1997) — arquitectura LSTM
- 🔍 **Lundberg & Lee** (NeurIPS 2017) — SHAP
- 🛡️ **NASA Ames Prognostics Center of Excellence** — repositorio público de datos

## 🛡️ Protección de mi propia obra

- 💻 **Código**: licencia MIT (ver [`LICENSE`](LICENSE)).
- 📄 **README, figuras y documentación**: **CC BY-NC 4.0**. Puedes compartirlos y adaptarlos citando la autoría y sin fines comerciales; para uso comercial, pide permiso.

## 🚀 Call to Action

```bash
📊 Revisa los resultados — results/ y la página de resultados
🧪 Ejecuta las pruebas — pytest -q
🌟 Dale Star a este repo si te resultó útil
🔄 Fork y adapta el pipeline a tus propios datos de sensores
📚 Cítalo con el botón "Cite this repository" de GitHub
```

---

> ### 💎 *"Un motor no avisa cuando va a fallar; sus sensores sí. Aprender a leerlos es la diferencia entre reparar y prevenir."*
> **— Elizabeth Díaz Familia, Sustainable AI Scientist (2026)**

**🛠️ Made with 💚, ☕, and rigorous machine-learning methodology for a more predictable world** ✈️

---

<a id="english"></a>
## 🇬🇧 English

**What is it?** A reproducible (seed 42) PyTorch LSTM pipeline that predicts the Remaining Useful Life of turbofan engines from sensors, tuned with Grid Search, compared with a Gradient Boosting baseline and explained with SHAP.

**Origin.** NASA C-MAPSS simulator, FD001 subset: 100 training engines (run to failure) and 100 test engines (truncated before failure, true RUL provided separately) (Saxena et al., 2008).

**Quick start.**

```bash
pip install -e ".[dev]"
python scripts/download_data.py
python -m predictive_maintenance.pipeline --data-dir data --out results
pytest -q
```

**Results (100 test engines).** LSTM: RMSE 13.37, MAE 10.02, NASA score 320.42. Baseline: RMSE 14.68, MAE 10.90, NASA score 434.48. As a maintenance alert (predicted RUL ≤ 30 cycles) the LSTM reaches precision 0.923, recall 0.960 and F1 0.941; the baseline reaches 0.952, 0.800 and 0.870. Recall matters most here: a missed failure usually costs more than an unneeded inspection.

**Limits.** Single run (seed 42), no confidence intervals. FD001 is simulated and does not extend to real engines or to FD002–FD004. RUL is capped at 125 cycles, a common convention.

**Data source.** Original: NASA Ames Prognostics Data Repository (Saxena & Goebel, 2008). This run used a public GitHub copy (`edwardzjl/CMAPSSData`) because NASA's servers were unreachable from the work environment; the download script verifies the FD001 structure. Data is not included in this repository.

**Protection of my own work.** Code: MIT. Documentation and figures: CC BY-NC 4.0.
