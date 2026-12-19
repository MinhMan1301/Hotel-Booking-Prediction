# Hotel-Booking-Prediction

Kaggle datasets : https://www.kaggle.com/datasets/mojtaba142/hotel-booking
this project will want to select the approriate algorithm in machine learning , and compare with basic model MLP in Neuron Network by Keras
, then by optimizing the model to compare with the best prediction by AI and me

## Exploratory Data Analysis

EDA was done on the train set only (the test set is never touched), starting with a data dictionary of every column. The target is `is_canceled`, with an overall cancel rate of 37%. Identity columns (`name`, `email`, `phone-number`, `credit_card`), leakage columns known only after booking (`reservation_status`, `reservation_status_date`, `assigned_room_type`, `booking_changes`) and `company` (94% missing) are dropped. Missing `agent` (13.6%) means the guest booked without an agent, so it is filled with "none". Correlation is checked separately for numerical and categorical features: `deposit_type` is the strongest signal (Non Refund cancels 99.4%), and Groups bookings and City Hotel cancel more often. Invalid values were found (bookings with 0 guests, negative or extreme `adr`), and 27% of rows are duplicates, which will be removed before splitting train and test.