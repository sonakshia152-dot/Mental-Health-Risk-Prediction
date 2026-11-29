from django.views.decorators.csrf import ensure_csrf_cookie
from django.shortcuts import render
from django.http import JsonResponse
from django.views.decorators.http import require_POST

import requests
import json
import os


FASTAPI_URL = os.getenv(
    "FASTAPI_URL", "http://127.0.0.1:8000"
)


@ensure_csrf_cookie
def home(request):
    return render(request, "mindlens/index.html")


# Individual assessment
@require_POST
def predict(request):

    try:
        data = json.loads(request.body)

        response = requests.post(
            f"{FASTAPI_URL}/predict",
            json=data,
            timeout=30
        )

        return JsonResponse(
            response.json(),
            status=response.status_code
        )

    except requests.RequestException:
        return JsonResponse(
            {"error": "Prediction service unavailable."},
            status=503
        )

    except ValueError:
        return JsonResponse(
            {"error": "Invalid JSON data."},
            status=400
        )


# Bulk assessment
@require_POST
def predict_batch(request):

    try:
        data = json.loads(request.body)

        response = requests.post(
            f"{FASTAPI_URL}/predict-batch",
            json=data,
            timeout=120
        )

        return JsonResponse(
            response.json(),
            status=response.status_code
        )

    except requests.RequestException:
        return JsonResponse(
            {"error": "Batch prediction service unavailable."},
            status=503
        )

    except ValueError:
        return JsonResponse(
            {"error": "Invalid JSON data."},
            status=400
        )