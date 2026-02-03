FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04

RUN apt-get update && apt-get install -y \
    python3.10 python3-pip ffmpeg git curl build-essential && \
    rm -rf /var/lib/apt/lists/*

RUN ln -sf python3.10 /usr/bin/python && ln -sf pip3 /usr/bin/pip

WORKDIR /app
COPY . /app

RUN pip install --upgrade pip
RUN pip install torch==2.3.0+cu121 --index-url https://download.pytorch.org/whl/cu121
RUN pip install -r requirements.txt

EXPOSE 8000
CMD ["uvicorn", "api-server-translation:app", "--host", "0.0.0.0", "--port", "8000"]
