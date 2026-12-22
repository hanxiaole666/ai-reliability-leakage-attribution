FROM pytorch/pytorch:2.2.1-cuda11.8-cudnn8-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    OMP_NUM_THREADS=6 \
    MKL_NUM_THREADS=6 \
    CUBLAS_WORKSPACE_CONFIG=:4096:8 \
    PYTHONUNBUFFERED=1

WORKDIR /app
COPY requirements.lock.txt ./
RUN pip install --no-cache-dir \
    numpy==1.26.4 pandas==2.0.3 scipy==1.17.1 \
    scikit-learn==1.5.2 torch_geometric==2.8.1 \
    xgboost==2.0.3 lightgbm==4.3.0 PyYAML==6.0.2 pytest==7.4.0

COPY . .

CMD ["python", "-m", "pytest", "tests/test_leakage.py", "-q"]
