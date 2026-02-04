from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework import status
from rest_framework.parsers import MultiPartParser, FormParser

from django.core.files.storage import default_storage

from ModelBackend.models.model_loader import predict_image


CLASS_NAMES = [
    "Melanoma",
    "Nevus",
    "Basal Cell Carcinoma",
    "Actinic Keratosis",
    "Benign Keratosis",
    "Dermatofibroma",
    "Vascular Lesion",
    "Squamous Cell Carcinoma"
]


class PredictAPIView(APIView):
    """
    POST /api/predict/
    Body: form-data
        - image: file
    Response:
        - prediction (str)
        - confidence (float %)
    """

    parser_classes = (MultiPartParser, FormParser)

    def post(self, request):
        if "image" not in request.FILES:
            return Response(
                {"error": "No image file provided"},
                status=status.HTTP_400_BAD_REQUEST
            )

        image = request.FILES["image"]

        # Save temporarily
        saved_path = default_storage.save(image.name, image)
        full_path = default_storage.path(saved_path)

        try:
            pred_idx, confidence = predict_image(full_path)
        except Exception as e:
            return Response(
                {"error": str(e)},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR
            )

        if pred_idx is None or not isinstance(pred_idx, int):
            return Response(
                {"error": "Model returned invalid prediction"},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR
            )

        return Response(
            {
                "prediction_index": pred_idx,
                "prediction": CLASS_NAMES[pred_idx],
                "confidence": round(confidence * 100, 2)
            },
            status=status.HTTP_200_OK
        )
