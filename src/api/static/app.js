document.addEventListener('DOMContentLoaded', () => {
    // ----------------------------------------------------
    // TAB NAVIGATION
    // ----------------------------------------------------
    const navButtons = document.querySelectorAll('.nav-btn');
    const tabContents = document.querySelectorAll('.tab-content');

    navButtons.forEach(button => {
        button.addEventListener('click', () => {
            // Remove active classes
            navButtons.forEach(btn => btn.classList.remove('active'));
            tabContents.forEach(content => content.classList.remove('active'));

            // Add active classes to current button and target section
            button.classList.add('active');
            const targetSection = button.getAttribute('data-target');
            document.getElementById(targetSection).classList.add('active');
        });
    });

    // ----------------------------------------------------
    // FLIGHT PRICE PREDICTOR
    // ----------------------------------------------------
    const flightForm = document.getElementById('flight-price-form');
    const flightResultBox = document.getElementById('flight-price-result');
    const flightResultValue = flightResultBox.querySelector('.result-value');

    flightForm.addEventListener('submit', async (e) => {
        e.preventDefault();
        
        const payload = {
            origin: document.getElementById('flight-origin').value,
            destination: document.getElementById('flight-destination').value,
            flightType: document.getElementById('flight-class').value,
            agency: document.getElementById('flight-agency').value,
            distance: parseFloat(document.getElementById('flight-distance').value),
            days_to_departure: parseInt(document.getElementById('flight-lead-time').value)
        };

        try {
            flightResultValue.textContent = 'Calculating...';
            flightResultBox.classList.remove('hidden');

            const response = await fetch('/predict/flight-price', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload)
            });

            const data = await response.json();
            if (response.ok) {
                flightResultValue.textContent = `$${data.predicted_price.toFixed(2)}`;
            } else {
                flightResultValue.textContent = 'Error: ' + (data.error || 'Failed to predict price');
            }
        } catch (error) {
            flightResultValue.textContent = 'Connection error';
        }
    });

    // ----------------------------------------------------
    // HOTEL RECOMMENDER
    // ----------------------------------------------------
    const hotelForm = document.getElementById('hotel-rec-form');
    const hotelResultBox = document.getElementById('hotel-rec-result');
    const recList = hotelResultBox.querySelector('.rec-list');
    const cacheBadge = hotelResultBox.querySelector('.cache-badge');

    hotelForm.addEventListener('submit', async (e) => {
        e.preventDefault();
        
        const payload = {
            user_id: parseInt(document.getElementById('rec-user-id').value)
        };

        try {
            recList.innerHTML = '<li>Retrieving recommendations...</li>';
            cacheBadge.classList.add('hidden');
            hotelResultBox.classList.remove('hidden');

            const response = await fetch('/recommend/hotels', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload)
            });

            const data = await response.json();
            if (response.ok) {
                recList.innerHTML = '';
                if (data.recommended_hotels && data.recommended_hotels.length > 0) {
                    data.recommended_hotels.forEach(hotel => {
                        const li = document.createElement('li');
                        li.textContent = hotel;
                        recList.appendChild(li);
                    });
                } else {
                    recList.innerHTML = '<li>No hotels recommended for this user.</li>';
                }
                
                if (data.cached) {
                    cacheBadge.classList.remove('hidden');
                }
            } else {
                recList.innerHTML = '<li>Error: ' + (data.error || 'Failed to fetch recommendations') + '</li>';
            }
        } catch (error) {
            recList.innerHTML = '<li>Connection error</li>';
        }
    });

    // ----------------------------------------------------
    // CHURN INTENT ANALYZER
    // ----------------------------------------------------
    const churnForm = document.getElementById('churn-score-form');
    const churnResultBox = document.getElementById('churn-score-result');
    const gaugeBar = churnResultBox.querySelector('.gauge-bar');
    const gaugeLabel = churnResultBox.querySelector('.gauge-label');
    const verdictValue = churnResultBox.querySelector('.verdict-value');

    churnForm.addEventListener('submit', async (e) => {
        e.preventDefault();

        const payload = {
            user_id: parseInt(document.getElementById('churn-user-id').value),
            price_flight: parseFloat(document.getElementById('churn-flight-price').value),
            total: parseFloat(document.getElementById('churn-hotel-spend').value),
            days: parseInt(document.getElementById('churn-hotel-days').value)
        };

        try {
            gaugeLabel.textContent = '...';
            verdictValue.textContent = 'Analyzing...';
            verdictValue.className = 'verdict-value';
            churnResultBox.classList.remove('hidden');

            const response = await fetch('/score/churn', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload)
            });

            const data = await response.json();
            if (response.ok) {
                const probPercent = Math.round(data.churn_probability * 100);
                gaugeLabel.textContent = `${probPercent}%`;
                
                // Color gauge ring based on risk
                const color = probPercent > 50 ? '#EF4444' : '#10B981';
                gaugeLabel.style.color = color;
                
                if (data.will_churn_hotel === 1) {
                    verdictValue.textContent = `High Risk (${probPercent}% probability)`;
                    verdictValue.classList.add('risk-high');
                } else {
                    verdictValue.textContent = `Low Risk (${probPercent}% probability)`;
                    verdictValue.classList.add('risk-low');
                }
            } else {
                verdictValue.textContent = 'Error: ' + (data.error || 'Failed to score churn');
            }
        } catch (error) {
            verdictValue.textContent = 'Connection error';
        }
    });

    // ----------------------------------------------------
    // ONLINE FEATURE STORE BROWSER
    // ----------------------------------------------------
    const fsSearchBtn = document.getElementById('fs-search-btn');
    const fsResultBox = document.getElementById('fs-result');

    fsSearchBtn.addEventListener('click', async () => {
        const userId = parseInt(document.getElementById('fs-user-id').value);
        
        try {
            fsResultBox.classList.add('hidden');
            
            const response = await fetch(`/features/user/${userId}`);
            const data = await response.json();
            
            if (response.ok) {
                document.getElementById('prof-name').textContent = data.name || `User ${userId}`;
                document.getElementById('prof-age-gender').textContent = `${data.age} / ${data.gender}`;
                document.getElementById('prof-company').textContent = data.company || 'Independent';
                document.getElementById('prof-avg-spend').textContent = `$${data.avg_spend.toFixed(2)}`;
                document.getElementById('prof-total-trips').textContent = data.total_trips;
                document.getElementById('prof-last-12m').textContent = data.trips_last_12m;
                document.getElementById('prof-pref-dest').textContent = data.pref_destination || 'None';
                
                fsResultBox.classList.remove('hidden');
            } else {
                alert(data.error || 'User not found in online feature store.');
            }
        } catch (error) {
            alert('Failed to connect to feature store service.');
        }
    });

});
