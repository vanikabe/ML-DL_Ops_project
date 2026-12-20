import pandas as pd
import pytest


@pytest.fixture
def df():
    data = {
        "listing_id": [1, 1, 2, 3, 4, 5],
        "latitude": [51.51, 51.51, 51.52, 51.53, 51.54, 51.55],
        "longitude": [-0.1, -0.1, -0.2, -0.1, -0.2, -0.1],
        "accommodates": [2, 2, 4, 3, 2, 5],
        "bathrooms": [1, 1, 2, 1, 1, 2],
        "bedrooms": [1, 1, 2, None, 1, 3],
        "beds": [1, 1, 2, 2, 1, 3],
        "minimum_nights": [2, 2, 3, 1, 2, 4],
        "neighbourhood_cleansed": ["Camden", "Camden", "Newham", "Camden", "Newham", "Camden"],
        "property_type": ["Entire rental unit"] * 6,
        "room_type": ["Entire home/apt"] * 6,
        "price": [100, 110, 150, 120, 90, 200]
    }

    return pd.DataFrame(data)
