# Usa una imagen base de Python compatible (3.9 para mejor soporte con ML)
FROM tiangolo/uvicorn-gunicorn-fastapi:python3.9

COPY ./requirements.txt /app/requirements.txt

# Instala las dependencias
RUN pip install --no-cache-dir --upgrade -r /app/requirements.txt

# Copia el código de la aplicación
COPY . /app

# Comando de inicio: Usa Uvicorn para FastAPI
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8888"]