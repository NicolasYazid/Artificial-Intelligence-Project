import joblib         # Carga los modelos guardados
import pandas as pd   # Manejo de tablas
import gradio as gr   # Pantalla del prototipo

VALOR_MALIGNO = 1                                                   # Clase positiva (maligno)
TOTAL_PACIENTES_ENTRENAMIENTO = 192495                              # Pacientes con los que se entrenaron los dos modelos
TITULO = "Clasificación de casos de tiroides (benigno o maligno)"   # Título de la pantalla
AVISO = "Prototipo escolar. El resultado no es un diagnóstico médico y no sustituye la valoración de un especialista."   # Aviso que se muestra en la pantalla

# Archivo de cada modelo que se puede elegir
ARCHIVOS_MODELOS = {
    "Red neuronal": "mejor_red_neuronal.joblib",          # Mejor red neuronal guardada en Colab
    "Árbol de decisión": "mejor_arbol_decision.joblib"}   # Mejor árbol de decisión guardado en Colab

# Orden de las columnas de entrada en el dataset
ORDEN_COLUMNAS = ["Age", "Gender", "Country", "Ethnicity", "Family_History", "Radiation_Exposure",
                  "Iodine_Deficiency", "Smoking", "Obesity", "Diabetes", "TSH_Level", "T3_Level", "T4_Level", "Nodule_Size"]

# Columnas numéricas: etiqueta, mínimo, máximo y valor inicial (rangos del dataset)
COLUMNAS_NUMERICAS = {
    "Age": ("Edad (años)", 15, 89, 52),                      # Edad
    "TSH_Level": ("Nivel de TSH", 0.1, 10.0, 5.04),          # Hormona TSH
    "T3_Level": ("Nivel de T3", 0.5, 3.5, 2.0),              # Hormona T3
    "T4_Level": ("Nivel de T4", 4.5, 12.0, 8.24),            # Hormona T4
    "Nodule_Size": ("Tamaño del nódulo", 0.01, 5.0, 2.51)}   # Tamaño del nódulo

# Columnas de texto y su etiqueta en la pantalla
COLUMNAS_DE_TEXTO = {
    "Gender": "Sexo",                                 # Sexo
    "Country": "País",                                # País
    "Ethnicity": "Etnia",                             # Etnia
    "Family_History": "Antecedentes familiares",      # Antecedentes familiares
    "Radiation_Exposure": "Exposición a radiación",   # Exposición a radiación
    "Iodine_Deficiency": "Deficiencia de yodo",       # Deficiencia de yodo
    "Smoking": "Fuma",                                # Fuma
    "Obesity": "Obesidad",                            # Obesidad
    "Diabetes": "Diabetes"}                           # Diabetes

# Explicación de cada dato, que se muestra a la derecha de su campo
EXPLICACIONES = {
    "Age": "Edad del paciente en años.",                                                # Edad
    "Gender": "Sexo del paciente.",                                                     # Sexo
    "Country": "País del paciente.",                                                    # País
    "Ethnicity": "Grupo étnico del paciente.",                                          # Etnia
    "Family_History": "Si algún familiar del paciente ha tenido cáncer de tiroides.",   # Antecedentes familiares
    "Radiation_Exposure": "Si el paciente ha estado expuesto a radiación, por ejemplo en tratamientos médicos. Es un factor de riesgo de cáncer de tiroides.",   # Exposición a radiación
    "Iodine_Deficiency": "Si al paciente le falta yodo, un mineral que la tiroides necesita para producir sus hormonas.",   # Deficiencia de yodo
    "Smoking": "Si el paciente fuma.",                                                                # Fuma
    "Obesity": "Si el paciente tiene obesidad.",                                                      # Obesidad
    "Diabetes": "Si el paciente tiene diabetes.",                                                     # Diabetes
    "TSH_Level": "Hormona que se produce en el cerebro y le indica a la tiroides cuánto trabajar.",   # Hormona TSH
    "T3_Level": "Una de las hormonas que produce la tiroides.",                                       # Hormona T3
    "T4_Level": "La otra hormona principal que produce la tiroides.",                                 # Hormona T4
    "Nodule_Size": "Tamaño del nódulo: una bolita o bulto que se forma en la tiroides."}              # Tamaño del nódulo

TRADUCCIONES = {"Yes": "Sí", "No": "No", "Female": "Mujer", "Male": "Hombre"}   # Valores del dataset que se muestran en español
NOMBRES_CONFIGURACION = {"entropy": "entropía", "relu": "ReLU"}                 # Nombres de la configuración que se muestran en español

modelos = {nombre: joblib.load(archivo) for nombre, archivo in ARCHIVOS_MODELOS.items()}   # Carga los dos modelos (incluyen el escalado)
nombre_modelo_inicial = list(ARCHIVOS_MODELOS)[0]                                          # Modelo elegido al abrir la pantalla
columnas_modelo = list(modelos[nombre_modelo_inicial].feature_names_in_)                   # Las 34 columnas con las que se entrenaron


def describir_modelo(nombre_modelo):   # Texto con la información del modelo elegido
    parametros = modelos[nombre_modelo].named_steps["modelo"].get_params()   # Configuración del modelo

    # Configuración que se muestra según el tipo de modelo
    if "hidden_layer_sizes" in parametros:
        capas = " y ".join(str(neuronas) for neuronas in parametros["hidden_layer_sizes"])                                   # Neuronas de cada capa oculta
        configuracion = f"capas ocultas de {capas} neuronas, activación {NOMBRES_CONFIGURACION[parametros['activation']]}"   # Configuración de la red
    else:
        configuracion = f"criterio {NOMBRES_CONFIGURACION[parametros['criterion']]}, profundidad máxima {parametros['max_depth']}"   # Configuración del árbol

    return f"**{nombre_modelo}**: modelo entrenado con **{TOTAL_PACIENTES_ENTRENAMIENTO:,} pacientes** ({configuracion})."   # Texto de la información


def explicar_campo(columna):   # Texto que se muestra a la derecha de un campo
    # Las columnas numéricas también muestran su rango
    if columna in COLUMNAS_NUMERICAS:
        _, minimo, maximo, _ = COLUMNAS_NUMERICAS[columna]                            # Rango del dataset
        return f"{EXPLICACIONES[columna]} En el dataset va de {minimo} a {maximo}."   # Explicación con su rango
    return EXPLICACIONES[columna]   # Explicación sola


def clasificar_caso(nombre_modelo, *valores):   # Clasifica un caso con el modelo elegido
    # Revisa que no falte ningún dato
    if any(valor is None for valor in valores):
        return "Completa todos los campos."   # Mensaje si falta un dato

    modelo = modelos[nombre_modelo]                                 # Modelo elegido
    posicion_maligno = list(modelo.classes_).index(VALOR_MALIGNO)   # Posición de la probabilidad de maligno

    caso = pd.DataFrame([dict(zip(ORDEN_COLUMNAS, valores))])                          # Tabla de una fila con el caso
    caso_numerico = pd.get_dummies(caso, columns=list(COLUMNAS_DE_TEXTO), dtype=int)   # Aplica one-hot como en Colab
    caso_numerico = caso_numerico.reindex(columns=columnas_modelo, fill_value=0)       # Pone las 34 columnas en el mismo orden

    probabilidad_maligno = modelo.predict_proba(caso_numerico)[0][posicion_maligno]            # Probabilidad de maligno
    clase = "Maligno" if modelo.predict(caso_numerico)[0] == VALOR_MALIGNO else "Benigno"      # Clase que dice el modelo
    return f"{nombre_modelo}: {clase} (probabilidad de maligno: {probabilidad_maligno:.1%})"   # Texto del resultado


# Pantalla del prototipo
with gr.Blocks(title=TITULO, analytics_enabled=False) as pantalla:
    gr.Markdown(f"# {TITULO}\n{AVISO}")   # Título y aviso

    selector_modelo = gr.Radio(choices=list(ARCHIVOS_MODELOS), value=nombre_modelo_inicial, label="Modelo")   # Elegir red neuronal o árbol
    informacion_modelo = gr.Markdown(describir_modelo(nombre_modelo_inicial))                                 # Información del modelo elegido
    selector_modelo.change(describir_modelo, inputs=selector_modelo, outputs=informacion_modelo)              # Cambia la información al elegir otro modelo

    entradas = []   # Campos del formulario

    # Crea una fila por cada columna: el campo a la izquierda y su explicación a la derecha
    for columna in ORDEN_COLUMNAS:
        with gr.Row(equal_height=True):
            # Columna numérica: campo para escribir un número
            if columna in COLUMNAS_NUMERICAS:
                etiqueta, minimo, maximo, valor_inicial = COLUMNAS_NUMERICAS[columna]                             # Datos del campo
                entradas.append(gr.Number(label=etiqueta, value=valor_inicial, minimum=minimo, maximum=maximo))   # Campo para escribir un número
            # Columna de texto: lista para elegir una opción
            else:
                valores = [nombre[len(columna) + 1:] for nombre in columnas_modelo if nombre.startswith(columna + "_")]   # Opciones que conoce el modelo
                opciones = [(TRADUCCIONES.get(valor, valor), valor) for valor in valores]                                 # Texto que se ve y valor que se usa
                entradas.append(gr.Dropdown(choices=opciones, value=valores[0], label=COLUMNAS_DE_TEXTO[columna]))        # Lista para elegir una opción
            gr.Markdown(explicar_campo(columna))   # Explicación a la derecha del campo

    boton_clasificar = gr.Button("Clasificar", variant="primary")                                     # Botón para clasificar
    resultado = gr.Textbox(label="Resultado")                                                         # Donde se muestra el resultado
    boton_clasificar.click(clasificar_caso, inputs=[selector_modelo] + entradas, outputs=resultado)   # Clasifica al dar clic

pantalla.launch(inbrowser=True)   # Abre la pantalla en el navegador