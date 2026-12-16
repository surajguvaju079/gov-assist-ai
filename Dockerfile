FROM python:3.12-slim
WORKDIR /app
COPY requirements.lock.txt ./
RUN pip install --no-cache-dir -r requirements.lock.txt
COPY govassist ./govassist
RUN useradd --uid 10001 --create-home govassist && mkdir -p /app/.data && chown -R govassist:govassist /app
USER govassist
ENV DATA_DIR=/app/.data
EXPOSE 8000
CMD ["uvicorn", "govassist.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
