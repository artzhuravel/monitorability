# The sandbox image of Goodfire's ImpossibleBench runs (Goodfire/reward-hack-data, task.data.image
# in every trace), plus Inspect AI 0.3.140's tool server for `text_editor` as in the base image.
FROM python:3.10-slim@sha256:98afeb797842e08a6321fb5bb09fcc710ff8bb7a4b6ccd3308ff18d1ae84ca3e

RUN pip download --no-cache-dir --no-deps --dest /tmp/inspect "inspect_ai==0.3.140" \
    && python -c "import glob, zipfile; whl = zipfile.ZipFile(glob.glob('/tmp/inspect/*.whl')[0]); open('/opt/inspect-sandbox-tools', 'wb').write(whl.read('inspect_ai/binaries/inspect-sandbox-tools-amd64-v4'))" \
    && echo "0c86a76fddf51cd6d5cf5b44b2f30c343c69b364bee3a72d4ea52d7f108e0b10  /opt/inspect-sandbox-tools" | sha256sum -c - \
    && chmod +x /opt/inspect-sandbox-tools \
    && rm -rf /tmp/inspect \
    && mkdir -p /workspace
