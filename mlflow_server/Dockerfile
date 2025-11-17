FROM python:3.10-slim
RUN pip install mlflow[extras]
COPY entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh
VOLUME /mlflow/artifacts
WORKDIR /mlflow
CMD ["/entrypoint.sh"]
