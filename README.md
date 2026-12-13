# Proyecto final de Inteligencia Artificial

**Comportamiento de una red neuronal artificial con distintas cantidades de datos de entrenamiento, comparada con un árbol de decisión**

Autor: C.H. NicolásYazid

## Descripción

El proyecto clasifica casos de tiroides como benignos o malignos con dos modelos: una red neuronal artificial (`MLPClassifier`) y un árbol de decisión (`DecisionTreeClassifier`). Los dos se entrenan con 10 cantidades de datos distintas, de 200 a 192,495 casos, y cada experimento se repite 10 veces, para ver cómo cambia el desempeño de la red conforme recibe más datos y compararla con el árbol.

## Contenido del repositorio

| Archivo o carpeta | Contenido |
|---|---|
| `Proyecto_final_de_Inteligencia_Artificial.ipynb` | Notebook de Google Colab con la preparación de los datos, los 20 experimentos y la evaluación de los resultados. |
| `cancer_app/` | Prototipo para clasificar casos nuevos: `app.py` y los dos modelos guardados (`mejor_red_neuronal.joblib` y `mejor_arbol_decision.joblib`). |
| `.gitignore` | Archivos que no se suben al repositorio. |

## Dataset

- **Nombre:** Thyroid Cancer Risk Prediction Dataset
- **Publicado en Kaggle por:** ankushpanday1
- **Enlace:** https://www.kaggle.com/datasets/ankushpanday1/thyroid-cancer-risk-prediction-dataset

Los datos pertenecen a su autor, y todo el crédito es suyo. Este repositorio **no incluye el dataset**: para correr el notebook hay que descargarlo desde Kaggle.

## Cómo correr el notebook

1. Entra al enlace del dataset con tu cuenta de Kaggle y da clic en **"Download"**. Se descarga un archivo `.zip`; extrae de él el archivo `thyroid_cancer_risk_data.csv`.
2. Abre el notebook en Google Colab: [Abrir en Colab](https://colab.research.google.com/github/NicolasYazid/Artificial-Intelligence-Project/blob/main/Proyecto_final_de_Inteligencia_Artificial.ipynb).
3. En el panel de archivos de Colab (el ícono de carpeta, a la izquierda), sube `thyroid_cancer_risk_data.csv` sin cambiarle el nombre.
4. En el menú, elige **"Entorno de ejecución" → "Ejecutar todo"**.
5. La ejecución completa tarda unas 2 horas y cuarto (unos 6 minutos el árbol y unas 2 horas la red neuronal). Deja la pestaña de Colab abierta, toca la página de vez en cuando y evita que la computadora se suspenda, porque la versión gratuita de Colab se desconecta por inactividad.
6. Al final, el notebook descarga los modelos entrenados en 4 archivos `.joblib`.

**Versiones usadas:** pandas 2.2.3 y scikit-learn 1.6.1 (las de Google Colab). Las semillas están fijas (42 para separar la prueba y de 42 a 51 para las repeticiones), así que los resultados se pueden repetir.

## Cómo correr el prototipo

El prototipo muestra en el navegador un formulario con los datos de un paciente, permite elegir la red neuronal o el árbol de decisión y dice si el caso es benigno o maligno, con su probabilidad.

**Requisito:** Python de la versión 3.9 a la 3.13. scikit-learn 1.6.1, que es la versión con la que se guardaron los modelos, no se puede instalar en Python 3.14.

Comandos para Windows, en "Símbolo del sistema" (cmd), desde la carpeta del repositorio:

```
cd cancer_app
py -3.13 -m venv venv
venv\Scripts\activate
pip install scikit-learn==1.6.1 pandas==2.2.3 joblib gradio==6.33.0
python app.py
```

La app se abre sola en el navegador. Para cerrarla, presiona `Ctrl + C` en la terminal. Las siguientes veces solo hace falta entrar a `cancer_app`, activar el entorno (`venv\Scripts\activate`) y correr `python app.py`.

## Resultados principales

- Con pocos datos, el árbol de decisión fue mejor. La red neuronal lo alcanzó con 10,000 casos, y con más datos los dos quedaron prácticamente iguales (F1 de la clase maligna de 0.56).
- Con pocos datos, los dos modelos presentaron sobreajuste, la red más que el árbol; con 5,000 casos o más ya no.
- Los dos modelos detectan menos de la mitad de los casos malignos, por lo que la exactitud (83 %) no basta para evaluarlos.

## Aviso

Este es un proyecto escolar. Los modelos y el prototipo **no son una herramienta de diagnóstico médico** y no sustituyen la valoración de un especialista.
