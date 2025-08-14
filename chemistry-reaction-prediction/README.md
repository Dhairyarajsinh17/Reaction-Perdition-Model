# Chemistry Reaction Prediction AI

This project aims to develop a machine learning model that predicts chemical reactions based on given reactants. The model is designed to assist chemists and researchers in understanding potential outcomes of chemical interactions.

## Project Structure

- `src/`: Contains the main source code for the project.
  - `model.py`: Implements the chemistry reaction prediction model, including architecture, training, and evaluation methods.
  - `predictor.py`: Responsible for making predictions using the trained model. It includes functions to load the model and predict reactions based on input reactants.
  - `utils.py`: Contains utility functions for data processing, such as loading data from CSV files, preprocessing input data, and formatting output results.

- `data/`: Contains sample data for training and testing the model.
  - `sample_reactions.csv`: A dataset of various chemical reactions formatted for model training.

- `requirements.txt`: Lists the dependencies required for the project, including libraries for data manipulation, machine learning, and other functionalities.

## Setup Instructions

1. Clone the repository:
   ```
   git clone <repository-url>
   cd chemistry-reaction-prediction
   ```

2. Install the required dependencies:
   ```
   pip install -r requirements.txt
   ```

## Usage

1. Train the model:
   - Use the `model.py` file to define and train the model on the provided dataset in `data/sample_reactions.csv`.

2. Make predictions:
   - Use the `predictor.py` file to load the trained model and predict reactions based on new input reactants.

## Example

```python
from src.predictor import predict_reaction

result = predict_reaction("H2 + O2")
print(result)
```

## Contributing

Contributions are welcome! Please open an issue or submit a pull request for any improvements or bug fixes.

## License

This project is licensed under the MIT License. See the LICENSE file for details.