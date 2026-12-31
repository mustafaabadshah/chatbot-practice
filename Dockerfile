FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app.py worker.py page.html instructions.md facts.md ./
COPY documents/ ./documents/
# Chats live outside the image, so an update or going back keeps them.
RUN useradd --uid 1000 --create-home bot && mkdir /data && chown bot /data
VOLUME /data
USER bot
EXPOSE 8080
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8080"]
