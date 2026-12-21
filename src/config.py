from pathlib import Path

# Paths (all relative to the repo root)
ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = ROOT / "data/raw/hotel_booking.csv"
TRAIN_PATH = ROOT / "data/processed/train.csv"
TEST_PATH = ROOT / "data/processed/test.csv"
MODELS_DIR = ROOT / "models"
LOGS_DIR = ROOT / "logs"

# Target + reproducibility
TARGET = "is_canceled"
SEED = 42
TEST_SIZE = 0.2

# Columns to drop (from EDA)
ID_COLS = ["name", "email", "phone-number", "credit_card"]
LEAK_COLS = ["reservation_status", "reservation_status_date", "assigned_room_type", "booking_changes"]
MISSING_COLS = ["company"]
DROP_COLS = ID_COLS + LEAK_COLS + MISSING_COLS

# Feature groups (from EDA, after data.clean)
NUM_COLS = [
    "lead_time", "arrival_date_year", "arrival_date_week_number", "arrival_date_day_of_month",
    "stays_in_weekend_nights", "stays_in_week_nights", "adults", "children", "babies",
    "is_repeated_guest", "previous_cancellations", "previous_bookings_not_canceled",
    "days_in_waiting_list", "adr", "required_car_parking_spaces", "total_of_special_requests",
]
CAT_COLS = [
    "hotel", "arrival_date_month", "meal", "country", "market_segment",
    "distribution_channel", "reserved_room_type", "deposit_type", "customer_type", "agent",
]
MIN_FREQ = 50  # groups with < 50 rows in train -> "infrequent" (rare agent/country)

# Training
N_SPLITS = 5
EPOCHS = 50
BATCH_SIZE = 512

# Threshold rule: staff review flagged bookings -> missing a cancel (FN) costs more than a false alarm (FP)
THRESHOLD_RULE = "recall"   # "recall" (reach RECALL_TARGET) or "f2" (F-beta with beta=2)
RECALL_TARGET = 0.90

# Monitoring
PSI_ALERT = 0.2  # PSI > 0.2 -> feature distribution shifted a lot
