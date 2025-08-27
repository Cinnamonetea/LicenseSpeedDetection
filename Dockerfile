from python:3.10
workdir /bot
copy requirements.txt ./
run pip install --upgrade setuptools
run pip install -r requirements.txt
copy . /bot
cmd ["python", "main.py"]
