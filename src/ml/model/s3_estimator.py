from pandas import DataFrame
import sys

from src.cloud_storage.aws_storage import SimpleStorageService
from src.exception import CustomerException
from src.ml.model.estimator import CustomerSegmentationModel


class CustomerClusterEstimator:
    """
    This class is used to save and retrieve model from the S3 bucket
    and perform predictions.
    """

    def __init__(self, bucket_name, model_path):
        """
        Parameters:
        ----------
        bucket_name : str
            Name of the S3 bucket.

        model_path : str
            S3 key (path) where the model is stored.
        """
        self.bucket_name = bucket_name
        self.model_path = model_path
        self.s3 = SimpleStorageService()
        self.loaded_model: CustomerSegmentationModel = None

    def is_model_present(self, model_path):
        """
        Check whether the model exists in the S3 bucket.
        """
        try:
            return self.s3.s3_key_path_available(
                bucket_name=self.bucket_name,
                s3_key=model_path
            )
        except Exception as e:
            raise CustomerException(e, sys) from e

    def load_model(self) -> CustomerSegmentationModel:
        """
        Load the model from S3.
        """
        try:
            return self.s3.load_model(
                self.model_path,
                bucket_name=self.bucket_name
            )
        except Exception as e:
            raise CustomerException(e, sys) from e

    def save_model(self, from_file, remove: bool = False) -> None:
        """
        Upload the trained model to S3.

        Parameters:
        ----------
        from_file : str
            Local path of the trained model.

        remove : bool
            If True, remove the local model after uploading.
        """
        try:
           self.s3.upload_file(
        from_filename=from_file,
        to_filename=self.model_path,
        bucket_name=self.bucket_name,
        remove=remove
)
        except Exception as e:
            raise CustomerException(e, sys) from e

    def predict(self, dataframe: DataFrame):
        """
        Predict customer cluster.

        Parameters:
        ----------
        dataframe : pandas.DataFrame

        Returns:
        -------
        Prediction result.
        """
        try:
            if self.loaded_model is None:
                self.loaded_model = self.load_model()

            return self.loaded_model.predict(dataframe)

        except Exception as e:
            raise CustomerException(e, sys) from e