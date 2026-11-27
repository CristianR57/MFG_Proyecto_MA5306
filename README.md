# MFG_Proyecto_MA5306

Proyecto para el curso MA5306: implementación y experimentación de un modelo de *Mean Field Games (MFG)* estocástico mediante **APAC-Net**, aplicado a distintos escenarios de prueba.

## Archivos principales

- `apac_fallguys_v3.py`: implementación del modelo MFG, entrenamiento de las redes y generación de visualizaciones y métricas.
- `run_experiments_d50.py`: ejecución automatizada de experimentos en dimensión 50 (D = 50), considerando distintas pistas y semillas.
- `to_csv.py`: conversión de los registros `out.txt` a archivos `out.csv`.

## Instalación

Se requiere Python y las siguientes bibliotecas:

```bash
pip install numpy matplotlib pillow
```

PyTorch debe instalarse según el hardware disponible (CPU o GPU).

## Ejecución

### Verificar disponibilidad de GPU

Antes de ejecutar los experimentos, se puede comprobar si PyTorch detecta la GPU y tiene CUDA disponible:

```bash
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA disponible:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'No detectada')"
```

Si `CUDA disponible` muestra `True`, PyTorch puede utilizar la GPU. Si muestra `False`, los experimentos se ejecutarán en CPU.

### Experimentos en D = 50

Ejecutar:

```bash
python run_experiments_d50.py
```

Este script ejecuta automáticamente los experimentos configurados para distintas pistas y semillas.

### Conversión de resultados a CSV

Ejecutar:

```bash
python to_csv.py
```

Este script recorre las carpetas de resultados y convierte los archivos `out.txt` en archivos `out.csv`.

## Resultados

Los experimentos generan modelos entrenados, registros de entrenamiento, métricas, gráficos y animaciones GIF, organizados en sus respectivas carpetas de salida.
