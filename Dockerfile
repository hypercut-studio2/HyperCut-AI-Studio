FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg fonts-dejavu-core libfreetype6 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && useradd -m editor && mkdir /data && chown editor /data
COPY engine engine
COPY dsl dsl
COPY perception perception
COPY interfaces interfaces
COPY web web
COPY launcher.py hypercut.py hypercut_sdk.py ./
USER editor
ENV HC_HOST=0.0.0.0 HC_HOME=/data
EXPOSE 8765
VOLUME ["/data"]
ENTRYPOINT ["python","launcher.py"]
