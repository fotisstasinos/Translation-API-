# Translation API


## Overview

This project offers a FastAPI-based server that handles text translation requests via HTTP POST. It supports two translator backends:

- **ArgosTranslate**: Uses installable language packages downloaded on demand.  
- **M2M100**: Uses Meta’s M2M100 opens source transformer model, with CUDA support and CPU fallback.

The API supports batch translation of JSON files where keys map to texts to be translated.

---

## Installation

### Requirements

- Python 3.10+  
- CUDA-enabled GPU recommended for M2M100, but CPU fallback available  
- Docker (optional, for containerized deployment)

## Setup

### Clone the repository:

```bash
git clone https://git.aegisresearch.eu/fstasinos/translation-api.git
cd <repo-directory> 
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Docker Deployment (optional)

Build and run the Docker container:
```bash
docker build -t translation-api .
docker run --gpus all -p 8000:8000 translation-api 
``` 

---

## API Usage
``` bash
POST /translate/{translator_type}
```

The API exposes a single endpoint for translation:


- **translator_type**: `argos` or `m2m100`  
- **Content-Type**: `multipart/form-data`  
- **Fields**:  
  - `source_lang`: Source language code (e.g., `en`)  
  - `target_lang`: Target language code (e.g., `fr`)  
  - `files`: JSON file containing key-value pairs to translate  

---

## Example Request
```bash
curl -X POST "http://localhost:8000/translate/argos"
-F "source_lang=en"
-F "target_lang=fr"
-F "files=@/full/path/to/input.json"
```
**Example input.json:** 
``` json 
{
"sentence1": "Hello, world!",
"sentence2": "How are you?"
} 
```

**Example response:**

``` json 
{
"sentence1": "Bonjour le monde !",
"sentence2": "Comment ça va ?"
} 
```

---

## Architecture

- **FastAPI** for HTTP server and endpoints  
- **ArgosTranslate** and **M2M100** backends, selectable per request  
- **Batch translation**: Accepts JSON files with multiple texts  
- **CUDA support**: Automatically uses GPU if available for M2M100  
- **CPU fallback**: If no GPU is available  

---



## License

This project is licensed under the MIT License.
