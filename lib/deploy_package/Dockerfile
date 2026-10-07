FROM python:3.11-slim

WORKDIR /app

# torch nella variante CPU: l'immagine resta di qualche GB invece di decine.
# Per servire su GPU usare un'immagine base CUDA e la variante torch adatta.
COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000"]
