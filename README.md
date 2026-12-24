# ResUNet Performance Testing

Evaluación conjunta de **Performance Metrics y Functional Performance Metrics** de un modelo de Deep Learning para Computer Vision desplegado en Amazon SageMaker, utilizando Apache JMeter y Python.

## 1. Objetivo

Evaluar el comportamiento de una infraestructura de inferencia de Deep Learning bajo condiciones de carga, considerando tanto el rendimiento de la infraestructura como la calidad funcional de las predicciones del modelo.

Para este experimento se utiliza ResUNet como modelo de segmentación semántica de pérdida ósea dental en radiografías periapicales.

## 2. Arquitectura

La infraestructura evaluada está compuesta por:

- Amazon API Gateway.
- AWS Lambda.
- Amazon SageMaker Real-Time Endpoint.
- GPU Instances (ml.g5.xlarge).
- Amazon S3.
- Amazon CloudWatch.
- Application Auto Scaling.

El despliegue de la infraestructura se encuentra documentado en el siguiente repositorio:

https://github.com/franciscogamarrarojas/resunet-aws-deployment

Apache JMeter genera solicitudes de inferencia mediante una API REST y almacena las máscaras de segmentación retornadas por el modelo. Posteriormente, Python compara las predicciones con sus correspondientes máscaras Ground Truth.

```mermaid
flowchart LR
    J[Apache JMeter] --> A[Amazon API Gateway]
    A --> L[AWS Lambda]
    L --> S[Amazon SageMaker Endpoint]
    B[Amazon S3] --> S
    S -. Metrics .-> C[Amazon CloudWatch]
    C -. Scaling policy .-> AS[Application Auto Scaling]
    AS -. Scale Out / In .-> S
    J --> P[Predicted Masks]
    P --> PY[Python Evaluation]
    GT[Ground Truth Masks] --> PY
    PY --> R[Functional Performance Metrics]
    J --> PM[Performance Metrics]
```

## 3. Tecnologías utilizadas

| Tecnología | Versión |
|---|---|
| Java | 11 |
| Apache JMeter | 5.6.3 |
| Python | 3.13.0 |
| NumPy | 2.1.3 |
| Pandas | 2.2.3 |
| Pillow | 12.3.0 |
| Matplotlib | 3.11.1 |
| Boto3 | No fijada |
| Groovy | Incluido en JMeter |

Se requiere adicionalmente el plugin Custom Thread Groups de Apache JMeter.

## 4. Estructura del repositorio

```text
resunet-performance-testing/
├── jmeter/
│   └── resunet_performance_test.jmx
├── scripts/
│   ├── validate_dataset.py
│   ├── monitor_instances.py
│   ├── evaluate_predictions.py
│   ├── consolidate_results.py
│   ├── plot_results.py
│   ├── test_functional_metrics.py
│   └── test_consolidate_results.py
├── data/
│   ├── Images/
│   ├── Masks (Radiograph-wise)/
│   └── Predicciones/
├── results/
├── requirements.txt
├── .gitignore
└── README.md
```

## 5. Métricas evaluadas

### Performance Metrics

- Average Response Time.
- Response Time Percentiles (P90, P95 y P99).
- Throughput.
- Error Rate.
- Concurrent Users.

### Functional Performance Metrics

- Precision.
- Recall (Sensitivity).
- Accuracy.
- Dice Coefficient.
- Intersection over Union (IoU).

### Infrastructure Metrics

- GPU Utilization.
- GPU Memory Utilization.
- CPU Utilization.
- Memory Utilization.
- Disk Utilization.
- Concurrent Requests per Model.
- Invocations.
- Model Latency.
- Overhead Latency.
- Invocation 4XX Errors.
- Invocation 5XX Errors.
- Current Instance Count.
- Desired Instance Count.

## 6. Diseño de la prueba

| Parámetro | Configuración |
|---|---|
| Duración | 20 minutos |
| Usuarios concurrentes máximos | 20 |
| Granularidad de análisis | 10 segundos |
| Radiografías disponibles | 200 |
| Instancias mínimas | 1 |
| Instancias máximas | 3 |
| Tipo de instancia | ml.g5.xlarge |
| Auto Scaling Target | 5 solicitudes concurrentes por modelo |
| Tipo de inferencia | Síncrona |

### Distribución de carga

| Fase | Intervalo | Usuarios |
|---|---|---|
| Baseline | 00:00 - 02:00 | 1 |
| Ramp-up | 02:00 - 05:00 | 1 a 20 |
| Steady State | 05:00 - 18:30 | 20 |
| Ramp-down | 18:30 - 19:30 | 20 a 1 |
| Recovery | 19:30 - 20:00 | 1 |

Las radiografías son seleccionadas aleatoriamente con reemplazo durante la ejecución de la prueba.

Cada predicción se almacena utilizando un identificador de imagen, un timestamp UTC y un identificador único de solicitud, permitiendo su posterior trazabilidad.

## 7. Instalación

### 7.1. Clonar el repositorio

```bash
git clone https://github.com/franciscogamarrarojas/resunet-performance-testing.git
cd resunet-performance-testing
```

### 7.2. Instalar dependencias de Python

```bash
python -m pip install -r requirements.txt
```

### 7.3. Instalar Apache JMeter

Descargar Apache JMeter 5.6.3:

https://jmeter.apache.org/download_jmeter.cgi

Instalar JMeter Plugins Manager:

https://jmeter-plugins.org/wiki/PluginsManager/

Desde Plugins Manager, instalar Custom Thread Groups.

Configurar Java y agregar el directorio bin de Apache JMeter a la variable de entorno PATH.

## 8. Preparación del dataset

El experimento utiliza las 200 radiografías correspondientes al conjunto de prueba del dataset DenPAR.

Colocar las radiografías originales en:

```text
data/Images/
```

Colocar las máscaras Ground Truth en:

```text
data/Masks (Radiograph-wise)/
```

Las radiografías y máscaras deben compartir el mismo identificador de archivo.

Ejemplo:

```text
data/Images/18.jpg
data/Masks (Radiograph-wise)/18.png
```

Las predicciones generadas durante la prueba serán almacenadas en:

```text
data/Predicciones/
```

El dataset no se distribuye como parte de este repositorio.

Validar el dataset:

```bash
python scripts/validate_dataset.py
```

## 9. Configuración de Apache JMeter

El plan de pruebas se encuentra en:

```text
jmeter/resunet_performance_test.jmx
```

### 9.1. Propiedades parametrizadas

| Propiedad | Descripción |
|---|---|
| api_host | Host de Amazon API Gateway, sin protocolo HTTPS |
| data_dir | Ruta absoluta al directorio data del repositorio |

La ruta de la API utilizada es:

```text
POST /api/v1/segment
```

El servicio recibe una radiografía en formato JPEG y retorna una máscara de segmentación en formato PNG.

### 9.2. Configuración de user.properties

Editar el archivo bin/user.properties de Apache JMeter e incorporar las siguientes propiedades:

```properties
sample_variables=IMAGE_ID,REQUEST_ID,REQUEST_TIMESTAMP,PREDICTION_NAME,PREDICTION_SAVED,PREDICTION_ERROR

jmeter.save.saveservice.output_format=csv
jmeter.save.saveservice.timestamp_format=ms
jmeter.save.saveservice.print_field_names=true
jmeter.save.saveservice.thread_counts=true
jmeter.save.saveservice.latency=true
jmeter.save.saveservice.connect_time=true
jmeter.save.saveservice.bytes=true
jmeter.save.saveservice.sent_bytes=true
```

Reiniciar Apache JMeter después de modificar sus propiedades.

## 10. Ejecución del experimento

Antes de iniciar una nueva ejecución, verificar que los directorios de predicciones y resultados no contengan archivos generados por pruebas anteriores.

### 10.1. Desplegar la infraestructura AWS

Seguir las instrucciones del repositorio:

https://github.com/franciscogamarrarojas/resunet-aws-deployment

Verificar que el endpoint de Amazon SageMaker se encuentre en estado InService y que la API de segmentación esté disponible.

Para reproducir las condiciones del experimento, configurar:

- Auto Scaling entre una y tres instancias.
- Target Tracking de cinco solicitudes concurrentes por modelo.
- Enhanced Metrics habilitadas.
- Permisos para publicar métricas en Amazon CloudWatch.
- Cuota de servicio suficiente para el escalamiento.
- API Gateway con throttling de 100 solicitudes por segundo y burst de 100.

### 10.2. Monitoreo de instancias

Desde AWS CloudShell, clonar este repositorio e ingresar a su directorio raíz.

Ejecutar:

```bash
python3 scripts/monitor_instances.py \
  --endpoint ENDPOINT_NAME \
  --region us-east-1 \
  --duration 1200 \
  --interval 10 \
  --output results/instance_monitoring.csv
```

Reemplazar ENDPOINT_NAME por el nombre del endpoint desplegado.

El script registra el número actual y deseado de instancias de SageMaker cada diez segundos.

Se requiere Boto3 y permisos IAM para ejecutar sagemaker:DescribeEndpoint.

### 10.3. Ejecutar la prueba de performance

Inmediatamente después de iniciar el monitoreo, ejecutar Apache JMeter en modo no gráfico desde el directorio raíz del repositorio local.

Ejemplo para Windows CMD:

```cmd
jmeter -n ^
  -t jmeter\resunet_performance_test.jmx ^
  -Japi_host=API_HOST ^
  -Jdata_dir="%CD%\data" ^
  -l results\performance_results.jtl ^
  -e ^
  -o results\performance_dashboard
```

Ejemplo para Linux:

```bash
jmeter -n \
  -t jmeter/resunet_performance_test.jmx \
  -Japi_host=API_HOST \
  -Jdata_dir="$PWD/data" \
  -l results/performance_results.jtl \
  -e \
  -o results/performance_dashboard
```

Reemplazar API_HOST por el host de Amazon API Gateway.

El directorio performance_dashboard debe estar vacío o no existir antes de la ejecución.

Durante la prueba, observar las métricas de infraestructura mediante Amazon CloudWatch.

### 10.4. Evaluación funcional

Una vez finalizada la prueba de performance, ejecutar:

```bash
python scripts/evaluate_predictions.py
```

El script compara cada predicción con su correspondiente máscara Ground Truth, aplicando el procesamiento necesario para obtener dimensiones de 640 × 640 píxeles.

Se calculan las siguientes métricas por predicción:

- Precision.
- Recall.
- Accuracy.
- Dice.
- IoU.

Archivos generados:

```text
results/functional_results.csv
results/functional_summary.csv
```

### 10.5. Consolidación de resultados

Descargar desde AWS CloudShell el archivo instance_monitoring.csv y colocarlo en el directorio local results.

Verificar que existan los siguientes archivos:

```text
results/performance_results.jtl
results/functional_results.csv
results/instance_monitoring.csv
```

Ejecutar:

```bash
python scripts/consolidate_results.py
```

Archivo generado:

```text
results/consolidated_results.csv
```

La consolidación integra las métricas de performance, las métricas funcionales y el número de instancias de SageMaker asociado temporalmente a cada solicitud.

### 10.6. Generación de gráficos

Ejecutar:

```bash
python scripts/plot_results.py
```

Los gráficos se generan con una granularidad de diez segundos.

```text
results/charts/
├── 01_response_time.png
├── 02_throughput.png
├── 03_error_rate.png
├── 04_functional_metrics.png
├── 05_auto_scaling.png
├── 06_concurrent_users.png
└── aggregated_results_10s.csv
```

### 10.7. Eliminación de infraestructura

Una vez finalizado el experimento y recopiladas las métricas de Amazon CloudWatch, eliminar la infraestructura siguiendo las instrucciones del repositorio de despliegue.

Las instancias GPU de Amazon SageMaker generan costos mientras permanecen desplegadas, incluso cuando no reciben solicitudes.

## 11. Resultados experimentales

### 11.1. Performance Metrics

| Métrica | Resultado |
|---|---:|
| Total Requests | 20,657 |
| Successful Requests | 20,611 |
| Failed Requests | 46 |
| Average Response Time | 897.84 ms |
| Minimum Response Time | 482 ms |
| Maximum Response Time | 3,144 ms |
| Median Response Time | 865 ms |
| P90 Response Time | 1,104 ms |
| P95 Response Time | 1,154 ms |
| P99 Response Time | 1,312 ms |
| Throughput | 17.25 req/s |
| Error Rate | 0.22% |

### 11.2. Functional Performance Metrics

Se evaluaron las 20,611 predicciones exitosas generadas durante la prueba de performance.

| Métrica | Promedio | Desviación estándar (pp) |
|---|---:|---:|
| Precision | 96.9744% | 2.7810 |
| Recall | 95.6655% | 2.9206 |
| Accuracy | 97.8365% | 1.1633 |
| Dice | 96.2682% | 2.0212 |
| IoU | 92.8759% | 3.6411 |

### 11.3. Impacto del Auto Scaling

Durante la prueba se observó un escalamiento horizontal de una a dos instancias GPU.

La siguiente comparación considera exclusivamente los períodos con veinte usuarios concurrentes.

| Métrica | 1 instancia | 2 instancias |
|---|---:|---:|
| Requests | 5,670 | 11,926 |
| Average Response Time | 1,087.46 ms | 827.56 ms |
| P90 Response Time | 1,167 ms | 960 ms |
| Precision | 96.9800% | 96.9632% |
| Recall | 95.6807% | 95.6732% |
| Accuracy | 97.8377% | 97.8383% |
| Dice | 96.2779% | 96.2667% |
| IoU | 92.8946% | 92.8733% |

Principales resultados:

- Reducción del 23.90% en el tiempo de respuesta promedio.
- Reducción del 17.74% en el percentil 90.
- Reducción aproximada del 50% en la utilización promedio de GPU observada tras el escalamiento.
- Diferencia máxima de 0.0213 puntos porcentuales entre los promedios de las métricas funcionales.

### 11.4. Consideraciones metodológicas

La evaluación funcional se realiza sobre las predicciones exitosas generadas durante la propia prueba de performance.

Las 20,611 predicciones corresponden a solicitudes realizadas sobre un conjunto de 200 radiografías seleccionadas aleatoriamente con reemplazo.

La comparación del escalamiento horizontal corresponde a dos períodos de una misma prueba con igual número de usuarios concurrentes, aunque no necesariamente con una tasa de solicitudes idéntica.

Por lo tanto, los resultados representan una comparación experimental descriptiva.

## 12. Validación de los scripts (opcional)

El repositorio incluye pruebas unitarias para validar el cálculo de las métricas funcionales y pruebas de integración para validar la consolidación de resultados.

```bash
python scripts/test_functional_metrics.py
python scripts/test_consolidate_results.py
```

Estas pruebas no requieren desplegar infraestructura AWS.

## 13. Conclusiones

La evaluación conjunta de Performance Metrics y Functional Performance Metrics permite analizar el comportamiento de soluciones de inteligencia artificial desde una perspectiva integral de Quality Engineering.

Los resultados experimentales muestran que el escalamiento horizontal estuvo acompañado de una mejora en los tiempos de respuesta, sin una degradación funcional relevante en las predicciones exitosas del modelo de Deep Learning.

Este proyecto integra Quality Engineering, Cloud Computing y Deep Learning dentro de una misma estrategia de evaluación.

## Autor

Francisco Alejandro André Gamarra Rojas

https://github.com/franciscogamarrarojas