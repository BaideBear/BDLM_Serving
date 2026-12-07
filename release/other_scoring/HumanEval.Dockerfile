FROM public.ecr.aws/docker/library/python:3.11-slim@sha256:7032841967d07aa3353905945dc186901c89b6b319c61425f4439f677a4a8a34
RUN python -m pip install --no-cache-dir --only-binary=:all: numpy==2.2.6 tqdm==4.67.1
USER 65534:65534
