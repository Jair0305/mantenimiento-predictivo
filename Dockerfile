FROM python:3.14-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir -e .
COPY modelos ./modelos
COPY resultados ./resultados
RUN useradd --create-home app && mkdir estado && chown app estado
USER app
EXPOSE 8765
CMD ["python", "-m", "mantenimiento", "--host", "0.0.0.0", "--sin-navegador"]