# Debe direccionar VS Code a la carpeta con los archivos:
# 1.- Archivo
# 2.- Abrir carpeta. Debe dar click en la carpeta que contiene los archivos de interés
#3.- A la izquierda, en el explorador deberá poder visualizar todos los archivos
#------------------------------------------------------------------------------------------------

# CÓDIGO STREAMLIT
# Ir a:   Ver/Terminal
# Crea un ambiente virtual (puedes usar otro nombre en lugar de 'venv'): coloca este código
#   python -m venv venv

#---------------------------------------------------------------------------------------
# Luego de crear el ambiente virtual, lo activas
#   .\venv\Scripts\activate   # En Windows
#---------------------------------------------------------------------------------------

#--------------------------------------------------------------------------------------------
# Cuando vuelva a iniciar sesión, debe volver a activar el ambiente virtual, ya no lo debe crear.
# En este caso debes abrir la carpeta con los archivos del caso.
#---------------------------------------------------------------------------------------------

# Instala la versión específica de scikit-learn
#   pip install scikit-learn==1.2.2
# Instala otras dependencias, incluyendo Streamlit
#  pip install streamlit pandas joblib
#-------------------------------------------------------------------------------------------------
# Desde la segunda vez: hacer:
# Si da error, debes ir a PowerShell de Window y:
#      Get-ExecutionPolicy                           Si es Restricted; ejecuta
#      Set-ExecutionPolicy RemoteSigned              Colocar Sí
# En consola de VSC:  .\venv\Scripts\activate

import streamlit as st
import pandas as pd
from joblib import load
import numpy as np

# ------------------------- Cargar modelo ------------------------------
clf = load('modelo_rfchurn_tunning.joblib')

# ------------------------- Opciones categóricas ------------------------------
sexo_options = [1, 2]
educacion_options = [1, 2, 3]
auto_options = [1, 2, 3, 4, 5]
riqueza_options = [1, 2, 3, 4, 5]
region_options = [1, 2, 3, 4]
binario_options = [0, 1]

# ------------------------- Reset ------------------------------
def reset_inputs():
    global edad, sexo, educacion, autoident, riqueza, region
    global diabetes, obesidad, exceso_peso
    global peso, talla, frutas

    edad = 0
    sexo = 1
    educacion = 1
    autoident = 1
    riqueza = 1
    region = 1
    diabetes = 0
    obesidad = 0
    exceso_peso = 0
    peso = 0.0
    talla = 0.0
    frutas = 0

reset_inputs()

# ------------------------- Título ------------------------------
st.title("Modelo de clasificación")
st.markdown("**Predicción de la Hipertensión, basada en características sociodemográficas y de salud**")
st.markdown("Dataset: Encuesta ENDES 2024, INEI")
st.markdown("---")
st.markdown("Curso: **Machine Learning en producción - Despliegue web**")
st.markdown("**Autores:**")
st.markdown(".   Julian Apaza")
st.markdown(".   Rodrigo Caballero")
st.markdown(".   Susana Portocarrero")
st.markdown("---")

# ------------------------- Formulario ------------------------------
with st.form("formulario"):
    col1, col2 = st.columns(2)

    with col1:
        edad = st.number_input("**Edad**", min_value=0, value=edad)

        sexo = st.selectbox(
            "**Sexo**",
            options=sexo_options,
            format_func=lambda x: "Hombre" if x == 1 else "Mujer"
        )

        educacion = st.selectbox(
            "**Educación**",
            options=educacion_options,
            format_func=lambda x: {
                1: "Hasta primaria",
                2: "Secundaria",
                3: "Superior"
            }[x]
        )

        autoident = st.selectbox(
            "**Autoidentificación**",
            options=auto_options,
            format_func=lambda x: {
                1: "Nativo",
                2: "Afro descendiente",
                3: "Blanco",
                4: "Mestizo",
                5: "Otro/No sabe"
            }[x]
        )

        riqueza = st.selectbox(
            "**Nivel de riqueza**",
            options=riqueza_options,
            format_func=lambda x: {
                1: "Más pobres",
                2: "Pobre",
                3: "Medio",
                4: "Rico",
                5: "Más rico"
            }[x]
        )
        
        region = st.selectbox(
            "**Región**",
            options=region_options,
            format_func=lambda x: {
                1: "Lima Metropolitana",
                2: "Resto Costa",
                3: "Sierra",
                4: "Selva"
            }[x]
        )

    with col2:
        

        diabetes = st.selectbox(
            "**¿Tiene diabetes?**",
            options=binario_options,
            format_func=lambda x: "Sí" if x == 1 else "No"
        )

        obesidad = st.selectbox(
            "**¿Presenta obesidad?**",
            options=binario_options,
            format_func=lambda x: "Sí" if x == 1 else "No"
        )

        exceso_peso = st.selectbox(
            "**¿Tiene exceso de peso?**",
            options=binario_options,
            format_func=lambda x: "Sí" if x == 1 else "No"
        )

        peso = st.number_input("**Peso (kg)**", min_value=0.0, value=peso)
        talla = st.number_input("**Talla (m)**", min_value=0.0, value=talla)

        frutas = st.number_input(
            "**Porciones de frutas y verduras semanal**",
            min_value=0,
            value=frutas
        )

    predict_button = st.form_submit_button("Predecir")

# ------------------------- Predicción ------------------------------
if predict_button:

    data = {
        'EDAD': [edad],
        'QSSEXO': [sexo],
        'educacion': [educacion],
        'AUTOIDENTIFICACION': [autoident],
        'RIQUEZA': [riqueza],
        'SHREGION': [region],
        'diabetes': [diabetes],
        'obesidad': [obesidad],
        'exceso_peso': [exceso_peso],
        'peso': [peso],
        'talla': [talla],
        'porciones_frutas': [frutas]
    }

    df = pd.DataFrame(data)

    # Predicción
    probabilities_classes = clf.predict_proba(df)[0]
    class_predicted = np.argmax(probabilities_classes)

    if class_predicted == 0:
        outcome = "No presenta riesgo Hipertensión"
        prob = probabilities_classes[0]
        color = "lightgreen"
    else:
        outcome = "Presenta riesgo de Hipertensión"
        prob = probabilities_classes[1]
        color = "lightcoral"

    st.markdown(
        f"<div style='background-color:{color}; padding:10px;'>"
        f"Resultado: <b>{outcome}</b><br>"
        f"Probabilidad: {round(float(prob),4)}"
        f"</div>",
        unsafe_allow_html=True
    )

# ------------------------- Reset ------------------------------
if st.button("Resetear"):
    reset_inputs()
    
# streamlit run app_streamlit.py       en la consola


#pip freeze > requirements.txt
# genera el archivo requirements para el despliegue web.

