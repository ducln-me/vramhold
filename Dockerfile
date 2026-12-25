FROM python:3.12-slim-bookworm
COPY LICENSE vramhold.py /opt/vramhold/
ENV PYTHONUNBUFFERED=1 VRAMHOLD_STATE_DIR=/run/vramhold
# Mount this directory in other containers, read-only, to use "vramhold status" there.
VOLUME /run/vramhold
ENTRYPOINT ["python3", "/opt/vramhold/vramhold.py"]
CMD ["hold"]
