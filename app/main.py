from src.data import split_and_save
from src.features import fit_and_save

if __name__ == "__main__":
    split_and_save("data/raw/hotel_booking.csv", target="is_canceled")
    preprocessor = fit_and_save()
    print("Saved preprocessor, output features:", len(preprocessor.get_feature_names_out()))