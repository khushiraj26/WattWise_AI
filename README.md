# WattWise AI

## Agentic Home Energy Management and Intelligent Cost Optimization

WattWise AI is a Streamlit application that combines household energy
analytics with an agentic language model interface. It helps users
explore estimated electricity consumption, inspect appliance level
usage, understand time of use pricing and evaluate practical energy
saving opportunities.

The application connects IBM Watsonx.ai to a collection of Python tools.
The model can request structured summaries and calculations through
function calls, then use the returned information to explain patterns
and recommendations in natural language. When Watsonx.ai credentials are
unavailable, the interface provides a deterministic rule based
demonstration response for selected question categories.

> **Data integrity notice:** The current implementation uses
> programmatically generated demonstration data. It does not ingest live
> smart meter readings or a real utility account. Displayed consumption,
> costs, anomalies and savings are illustrative estimates, not measured
> household outcomes.

## Table of Contents

1.  [Project Overview](#projectoverview)
2.  [Problem Statement](#problemstatement)
3.  [Project Objectives](#projectobjectives)
4.  [Dataset and Data Generation](#datasetanddatageneration)
5.  [Technology Stack](#technologystack)
6.  [Exploratory and Descriptive
    Analysis](#exploratoryanddescriptiveanalysis)
7.  [Data Processing and Calculation
    Logic](#dataprocessingandcalculationlogic)
8.  [Agent Architecture and
    Methodology](#agentarchitectureandmethodology)
9.  [Evaluation and Validation](#evaluationandvalidation)
10. [Key Technical Findings](#keytechnicalfindings)
11. [Project Structure](#projectstructure)
12. [Installation and Execution](#installationandexecution)
13. [Reproducibility](#reproducibility)
14. [Limitations](#limitations)
15. [Future Improvements](#futureimprovements)
16. [Conclusion](#conclusion)
17. [References](#references)

<a id="projectoverview"></a>

## 1. Project Overview

WattWise AI is designed as an interactive home energy analysis
assistant. The application brings together four complementary
capabilities:

1.  **Consumption dashboard:** summarizes monthly electricity usage,
    estimated billing cost and the contribution of individual
    appliances.
2.  **Appliance analysis:** calculates estimated energy consumption and
    cost from appliance power ratings and assumed daily operating hours.
3.  **Savings planner:** highlights unusual monthly values, estimates
    the financial effect of shifting selected loads to off peak periods
    and displays predefined efficiency recommendations.
4.  **AI energy advisor:** accepts natural language questions and uses
    IBM Watsonx.ai tool calling to retrieve structured analysis before
    composing an answer.

The project demonstrates how deterministic calculations and domain
specific functions can be exposed to a language model as tools. The
language model provides the conversational interface. Python functions
remain responsible for the underlying calculations and data retrieval.

<a id="problemstatement"></a>

## 2. Problem Statement

Household electricity bills combine many sources of demand. Appliance
power ratings, operating duration, seasonal usage and electricity tariff
periods all influence the final cost. A monthly bill alone may not
explain which devices contribute most to consumption or which operating
changes could reduce expenditure.

WattWise AI addresses this problem by organizing estimated household
demand into monthly, appliance level and hourly views. It also offers a
conversational interface through which a user can ask questions about
consumption patterns and potential savings.

A data driven application is appropriate because energy usage can be
represented through measurable quantities such as kilowatt hours, power
demand, operating duration and tariff rates. These quantities support
transparent calculations and comparisons. A language model can make the
results easier to explore, but it should not replace the numerical
calculation layer.

<a id="projectobjectives"></a>

## 3. Project Objectives

1.  Present an accessible summary of monthly electricity consumption and
    estimated cost.
2.  Break down estimated demand by appliance using rated power and
    assumed daily operating hours.
3.  Illustrate how seasonal assumptions influence monthly consumption.
4.  Show a representative 24 hour residential load profile.
5.  Compare peak and off peak electricity costs for selected appliances.
6.  Flag unusually high or low monthly values using a statistical
    threshold.
7.  Provide prioritized energy efficiency suggestions.
8.  Allow natural language interaction through IBM Watsonx.ai function
    calling.
9.  Validate and sanitize user input and apply basic output checks.
10. Clearly communicate that generated data and projected savings are
    estimates.

<a id="datasetanddatageneration"></a>

## 4. Dataset and Data Generation

### 4.1 Source

There is no imported CSV dataset in the supplied implementation. The
`energy_data.py` module generates synthetic household energy data from
predefined appliance assumptions, seasonal multipliers, tariff rates and
random variation.

Consequently, there is no external dataset URL, published sample count
or independently observed target variable to report.

### 4.2 Appliance assumptions

The generator defines 15 appliance categories. Each category has a
representative power rating in watts and an assumed average daily
operating duration.

```text
  Appliance                    Rated power in watts   Assumed daily use in hours
  ========================== ====================== ============================
  Air Conditioner                              1500                          6.0
  Electric Water Heater                        4000                          3.0
  Clothes Dryer                                5000                          1.0
  Refrigerator                                  150                         24.0
  Washing Machine                               500                          0.8
  Dishwasher                                   1200                          0.7
  Oven or Range                                2400                          0.8
  Microwave                                    1100                          0.3
  Lighting                                      300                          5.0
  Television                                    120                          4.0
  Desktop Computer                              200                          3.0
  Electric Vehicle Charger                     7200                          1.5
  Pool Pump                                    1500                          4.0
  Space Heater                                 1500                          2.0
  Coffee Maker                                  900                          0.2
```

These values are model assumptions embedded in source code. They should
not be interpreted as measured values for a particular home.

### 4.3 Tariff assumptions

The application uses the following illustrative rates:

```text
  Tariff period      Rate per kWh Configured time window
  ================ ============== ==============================
  Peak                     \$0.28 Weekdays from 7 AM to 11 PM
  Off peak                 \$0.12 Overnight and weekends
  Super off peak           \$0.08 Midnight to 6 AM on weekends
```

The monthly cost generator assumes that 68 percent of energy is billed
at the peak rate and 32 percent at the off peak rate. The super off peak
rate is used in selected scheduling recommendations but it is not
included in the standard monthly blended cost calculation.

These are fixed demonstration values. Actual utility tariffs vary by
provider, region, season and customer plan.

### 4.4 Seasonal assumptions

A month specific multiplier is applied to appliance consumption to
represent broad seasonal variation. The largest configured multipliers
occur in July and August. The generator uses a further random factor
between 0.92 and 1.08 when producing monthly summary records.

### 4.5 Generated data fields

```text
  =======================================================================
  Generated view          Main fields             Purpose
  ======================= ======================= =======================
  Monthly summary         Month, Month number,    Monthly trend and cost
                          Year, Total kWh,        comparison
                          Estimated cost,         
                          Seasonal multiplier     

  Appliance breakdown     Appliance, Power watts, Appliance contribution
                          Daily hours, Monthly    analysis
                          kWh, Monthly cost,      
                          Percentage              

  Hourly profile          Hour, Hour number, Load Daily demand profile
                          kW, Peak indicator,     and tariff context
                          Rate per kWh            
  =======================================================================
```

The monthly summary generator can produce up to 24 months through the
tool interface. The dashboard requests 12 months. Appliance breakdowns
are generated from the current seasonal multiplier and fixed appliance
assumptions.

### 4.6 Data limitations and assumptions

1.  Monthly records use a fixed 30 day month approximation.
2.  Appliance ratings and daily usage durations are representative
    assumptions rather than household observations.
3.  Monthly random variation is not seeded, so repeated runs can produce
    different monthly summaries.
4.  The hourly profile is a predefined typical weekday curve, not a
    profile learned from interval meter readings.
5.  The cost model uses a fixed 68 to 32 peak and off peak allocation.
6.  No target labels, train and test partitions or independently
    collected observations are provided.
7.  The implementation does not establish that the assumed appliance mix
    represents a specific population.

<a id="technologystack"></a>

## 5. Technology Stack

```text
  =======================================================================
  Technology                          Role in the project
  =================================== ===================================
  Python                              Application logic, energy
                                      calculations, tool execution and
                                      validation

  Streamlit 1.41.1                    Interactive dashboard, navigation,
                                      input controls and chat interface

  IBM Watsonx.ai SDK 1.1.21           Model inference and function
                                      calling integration

  IBM Granite 4 H Small               Default language model identifier
                                      configured for the AI advisor

  Pandas 2.1.4                        Tabular representation and
                                      aggregation of generated energy
                                      data

  NumPy 1.26.4                        Numerical computing dependency

  Plotly 5.24.1                       Interactive consumption, appliance
                                      and savings visualizations

  python dotenv 1.0.1                 Loading local environment
                                      configuration

  Requests 2.32.3                     HTTP client dependency

  python dateutil 2.9.0               Date and time utility dependency
  =======================================================================
```

Jupyter Notebook, Google Colab, Matplotlib, Seaborn and Scikit Learn are
not used by the supplied application files and are therefore not
presented as project dependencies.

<a id="exploratoryanddescriptiveanalysis"></a>

## 6. Exploratory and Descriptive Analysis

The current project performs descriptive analysis on generated records
rather than exploratory analysis on an imported research dataset.

### 6.1 Data inspection and summaries

Pandas DataFrames organize monthly summaries, appliance level
calculations and hourly load values. The dashboard displays current
month metrics, the preceding month comparison, a 12 month average and
the appliance with the largest estimated share.

### 6.2 Distribution and contribution analysis

The appliance view sorts categories by monthly kWh in descending order.
A donut chart communicates each appliance's share of the generated
monthly total. A corresponding table exposes the underlying power
rating, assumed daily duration, monthly consumption and estimated cost.

### 6.3 Time based analysis

The monthly chart combines energy consumption bars with an estimated
cost line. The hourly chart displays a fixed 24 hour load profile and
differentiates configured peak hours from off peak hours.

### 6.4 Anomaly screening

The `detect_anomalies` function calculates a z score for each monthly
consumption value:

The z score is the observed monthly value minus the window mean, divided by the sample standard deviation.

where (x_i) is the monthly consumption, (`\bar`{=tex}{x}) is the mean of
the generated monthly values and (s) is their sample standard deviation.

A month is flagged when the absolute z score exceeds 1.5. The result
includes the month, consumption, direction of deviation and z score.

This is a global mean and standard deviation screen. Although the
function description refers to seasonal averages, the current
implementation does not calculate a separate seasonal baseline or adjust
the anomaly score for seasonality. A flagged month is therefore an
unusual value relative to the selected generated window, not proof of an
appliance fault or billing problem.

### 6.5 Visualizations available in the application

1.  Monthly electricity consumption and estimated cost.
2.  Appliance energy share.
3.  24 hour average load profile.
4.  Projected monthly savings by strategy.
5.  Appliance breakdown table and top five appliance summary.


<a id="dataprocessingandcalculationlogic"></a>

## 7. Data Processing and Calculation Logic

### 7.1 Appliance energy calculation

Daily energy consumption is calculated from rated power and operating
duration:

\[ E\_{`\text{daily}`{=tex}} =
`\frac{P_{\text{watts}} \times H_{\text{daily}}}{1000}`{=tex} \]

Monthly appliance consumption is approximated as:

\[ E\_{`\text{monthly}`{=tex}} = E\_{`\text{daily}`{=tex}}
`\times 30`{=tex} `\times `{=tex}M \]

where (M) is the configured seasonal multiplier.

### 7.2 Monthly cost estimation

The standard blended monthly cost applies the configured peak and off
peak shares:

\[ C = E\_{`\text{monthly}`{=tex}}
`\times `{=tex}(0.68R\_{`\text{peak}`{=tex}} +
0.32R\_{`\text{off peak}`{=tex}}) \]

The calculation is a simplified tariff model. It does not reconstruct
actual interval billing or account for fixed charges, taxes, demand
charges or other tariff components.

### 7.3 Appliance cost estimation

The appliance estimator accepts a selected appliance, daily operating
hours and a tariff option. It calculates daily kWh, 30 day monthly kWh
and estimated monthly cost. The AI tool implementation also reports all
peak, all off peak and blended cost scenarios.

### 7.4 Load shifting analysis

The application identifies the clothes dryer, washing machine,
dishwasher and electric vehicle charger as shiftable loads. It compares
the cost of applying the peak rate to their combined estimated
consumption with the cost of applying the off peak rate.

This is a tariff comparison, not a measured reduction in energy
consumption. Moving an appliance to another time can lower cost under a
time of use tariff without reducing the number of kWh consumed.

### 7.5 Input validation and preprocessing

The `guardrails.py` module provides application level controls:

1.  Rejects empty inputs and messages longer than 2,000 characters.
2.  Checks for selected prompt injection phrases.
3.  Filters selected categories of off topic requests.
4.  Requires an energy related keyword or an allowed general household
    phrase.
5.  Removes control characters and normalizes excessive whitespace.
6.  Checks generated responses for empty or very short content and
    selected instruction leakage phrases.
7.  Appends an estimate disclaimer when configured uncertainty phrases
    appear in the response.

These are lightweight rule based checks. They are not a complete
security boundary or a substitute for adversarial testing.

No categorical encoding, feature scaling, imputation, feature selection
or machine learning preprocessing pipeline is present because the
supplied project does not train a predictive estimator.

<a id="agentarchitectureandmethodology"></a>

## 8. Agent Architecture and Methodology

### 8.1 Application flow

The application follows a tool augmented language model architecture:

1.  Streamlit collects a user question and optional monthly consumption
    and cost inputs.
2.  The input guardrail validates and sanitizes the question.
3.  The application adds the user's entered kWh, cost and target
    percentage as context.
4.  IBM Watsonx.ai receives the conversation and the declared function
    schemas.
5.  The model may request one or more Python tools.
6.  The tool executor dispatches each request to a deterministic
    calculation or data generation function.
7.  Tool results are returned to the model as JSON serialized content.
8.  The model produces a natural language response.
9.  Output checks run before the response is displayed in the chat
    interface.

The agent loop is limited to eight model iterations for a single user
request.

### 8.2 Available tools

```text
  =======================================================================
  Tool                                Function
  =================================== ===================================
  `get_monthly_consumption`           Returns monthly kWh and estimated
                                      cost history

  `get_appliance_breakdown`           Returns appliance consumption and
                                      cost contribution

  `get_hourly_usage_profile`          Returns the 24 hour load curve and
                                      tariff context

  `get_savings_recommendations`       Returns predefined efficiency
                                      suggestions with priority filtering

  `detect_consumption_anomalies`      Flags monthly values beyond the
                                      configured z score threshold

  `calculate_appliance_cost`          Estimates an appliance's
                                      consumption and cost for a supplied
                                      schedule

  `get_peak_offpeak_analysis`         Estimates the cost difference for
                                      shifting selected appliances

  `calculate_20pct_reduction_plan`    Allocates a user supplied reduction
                                      target across five strategy
                                      categories

  `estimate_hvac_savings`             Estimates HVAC related savings from
                                      predefined actions
  =======================================================================
```

The reduction plan and HVAC tools return scenario estimates based on
fixed percentage assumptions. They do not optimize a household schedule
from measured interval data. The allocation of a target across
categories should not be interpreted as evidence that each action will
deliver the stated savings.

### 8.3 Model configuration

The default model identifier is Granite 4 H Small. The application
reads the IBM API key, project ID and regional endpoint from environment
variables. Model inference is initialized with a configurable token
limit and temperature.

The model is responsible for selecting tools and composing explanations.
The Python functions are responsible for the calculations exposed by
those tools.

### 8.4 Demo mode

When the API key or project ID is absent or model initialization fails,
the application can use a local demo response function. This function
selects a response template using keyword matching. It is useful for
demonstrating the interface without a live model connection but it is
not equivalent to agentic reasoning or live tool selection.

<a id="evaluationandvalidation"></a>

## 9. Evaluation and Validation

### 9.1 Predictive model metrics

This repository does not contain a supervised or unsupervised model
training workflow. There is no labeled evaluation dataset, train and
test split, cross validation procedure or fitted predictive estimator in
the supplied files.

For that reason, accuracy, precision, recall, F1 score, ROC AUC,
confusion matrix, MAE, MSE, RMSE and R squared are not applicable and
are intentionally not reported. Reporting these metrics would imply an
experiment that the current implementation does not perform.

### 9.2 Implemented validation

```text
  =======================================================================
  Area                    Current validation or   Interpretation
                          control                 
  ======================= ======================= =======================
  User input              Length, topic and       Basic input filtering
                          phrase checks           

  Input normalization     Control character       Consistent text
                          removal and whitespace  handling
                          normalization           

  Tool dispatch           Named function routing  Controlled tool
                          with exception handling execution

  Tool arguments          Basic integer bounds    Limited argument
                          for selected month      normalization
                          parameters              

  Model execution         Eight iteration limit   Prevents an unbounded
                                                  agent loop

  Model output            Empty response, short   Basic output screening
                          response and selected   
                          phrase checks           

  Energy anomaly screen   Absolute z score        Descriptive threshold,
                          greater than 1.5        not predictive
                                                  validation
  =======================================================================
```

### 9.3 Important numerical validation considerations

The current implementation is a demonstration prototype. Before using
its outputs for household decisions, the calculation layer should be
tested against known examples and reconciled with real utility bills.

There are also implementation details that merit attention:

1.  The monthly summary applies random variation, while the appliance
    breakdown does not apply the same random factor. Values across these
    views are not guaranteed to reconcile exactly.
2.  The hourly profile marks hours 7 through 22 as peak, while some tool
    descriptions express the peak window as 7 AM to 11 PM. The tariff
    boundary should be represented once and reused consistently.
3.  The monthly generator subtracts 30 day intervals to approximate
    month offsets. Calendar month arithmetic would be more accurate.
4.  The 20 percent reduction plan distributes a requested target across
    fixed strategy weights. It does not independently calculate whether
    the proposed actions can achieve that target for the supplied
    household.
5.  HVAC strategy estimates can overlap. The source code itself warns
    against summing all individual HVAC savings estimates.

<a id="keytechnicalfindings"></a>

## 10. Key Technical Findings

The following are findings about the implementation and its analytical
design, not measured findings about real household behavior.

1.  **Transparent calculation layer:** appliance consumption and tariff
    cost are calculated in Python, allowing the numerical assumptions to
    be inspected independently of the language model.
2.  **Seasonality is explicitly represented:** month specific
    multipliers provide a simple mechanism for demonstrating seasonal
    demand changes.
3.  **Appliance level visibility supports prioritization:** ranking
    appliance categories by estimated kWh makes it possible to identify
    which assumptions drive the simulated energy profile.
4.  **Tariff shifting affects cost rather than necessarily affecting
    consumption:** the load shifting calculation compares different
    rates for the same estimated energy quantity.
5.  **The anomaly method is a screening heuristic:** the z score
    threshold can identify unusual generated values but it does not
    establish a causal explanation.
6.  **The conversational layer is separated from calculations:**
    function calling lets the model request structured results rather
    than relying entirely on free form numerical reasoning.
7.  **Demo mode is intentionally limited:** keyword based templates keep
    the interface demonstrable when cloud model credentials are not
    configured.

<a id="projectstructure"></a>

## 11. Project Structure

The supplied files establish the following application structure. The
repository may contain additional files that were not included in the
material available for this review.

``` text
WattWise AI/
|
|   app.py
|   energy_data.py
|   tools.py
|   guardrails.py
|   requirements.txt
|   .env.example
|   .gitignore
|   README.md
```

```text
  =======================================================================
  File                                Responsibility
  =================================== ===================================
  `app.py`                            Streamlit pages, charts, session
                                      state, chat interface, Watsonx.ai
                                      client and agent loop

  `energy_data.py`                    Appliance assumptions, tariff
                                      definitions, seasonal factors,
                                      generated records and anomaly
                                      calculation

  `tools.py`                          Function schemas, tool dispatch and
                                      energy analysis implementations

  `guardrails.py`                     Input validation, sanitization,
                                      output checks and data disclaimers

  `requirements.txt`                  Pinned Python package versions

  `.env.example`                      Template for local IBM Watsonx.ai
                                      and application configuration

  `.gitignore`                        Excludes credentials, virtual
                                      environments, caches and local
                                      artifacts

  `README.md`                         Project documentation
  =======================================================================
```

<a id="installationandexecution"></a>

## 12. Installation and Execution

### 12.1 Prerequisites

1. Python 3.11 recommended for the pinned dependency configuration.
2. Git for repository cloning and version control.
3. An IBM Cloud API key and watsonx.ai project ID for live model inference. These credentials are optional when running the application in demo mode.

### 12.2 Clone the Repository

Clone the GitHub repository and navigate to the project directory.

```bash
git clone https://github.com/USERNAME/REPOSITORY.git
cd REPOSITORY
```

Replace `USERNAME` and `REPOSITORY` with the actual GitHub account name and repository name.

### 12.3 Create and Activate a Virtual Environment

A virtual environment provides an isolated Python environment for the project dependencies.

**Windows PowerShell**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS and Linux**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

Verify the Python installation:

```bash
python --version
```

### 12.4 Install Dependencies

Upgrade pip before installing the project dependencies.

```bash
python -m pip install --upgrade pip
```

Install all pinned dependencies from the supplied requirements file.

```bash
python -m pip install -r requirements.txt
```

The dependency configuration includes:

| Package | Version |
|---|---|
| Streamlit | 1.41.1 |
| IBM watsonx.ai | 1.1.21 |
| Python dotenv | 1.0.1 |
| Pandas | 2.1.4 |
| NumPy | 1.26.4 |
| PyArrow | 17.0.0 |
| Plotly | 5.24.1 |
| Requests | 2.32.3 |
| Python dateutil | 2.9.0 |

PyArrow is pinned to version 17.0.0 to maintain compatibility with NumPy 1.26.4.

Verify the installed dependencies:

```bash
python -m pip check
```

### 12.5 Configure Environment Variables

Create a local `.env` file in the project root directory. Refer to `.env.example` for the required configuration and replace the placeholder values with your own credentials.

```dotenv
IBM_API_KEY=your_ibm_cloud_api_key
IBM_REGION_URL=https://your-region.ml.cloud.ibm.com/
IBM_PROJECT_ID=your_watsonx_project_id
LLM_MODEL_ID=your_model_identifier
MAX_TOKENS=2048
TEMPERATURE=0.3
DEBUG_MODE=false
```

**Security Considerations**

- Never commit `.env` files or expose API keys in public repositories.
- Keep credentials private and use environment variables for sensitive configuration.
- The supplied `.gitignore` excludes environment files and Streamlit secrets.

### 12.6 Run the Application

Start the Streamlit application from the project root directory.

```bash
python -m streamlit run app.py
```

Once the application starts, Streamlit displays a local URL in the terminal.

Open the displayed address in your browser to access WattWise AI.


### 12.7 Using the application

1.  Open the Dashboard to inspect the generated monthly summary and
    visualizations.
2.  Open Appliance Analysis to compare appliance level consumption and
    estimate a custom appliance schedule.
3.  Open Savings Planner to inspect anomaly flags, load shifting
    estimates and predefined efficiency tips.
4.  Open AI Energy Advisor to enter monthly kWh, monthly cost and a
    reduction target.
5.  Ask an energy related question. With valid Watsonx.ai credentials,
    the model can use the available tools. Without credentials, selected
    questions are answered through demo templates.

<a id="reproducibility"></a>

## 13. Reproducibility

1.  Use the pinned dependency versions in the supplied requirements file
    to reduce environment variation.
2.  Keep the appliance ratings, daily use assumptions, seasonal
    multipliers and tariff rates unchanged when comparing runs.
3.  Note that the monthly generator uses Python's `random.uniform`
    without a fixed seed. Monthly values are therefore not exactly
    reproducible between independent runs.
4.  The generator uses the current system date, so the labels and month
    sequence change over time.
5.  The application creates data dynamically. No static training dataset
    or serialized model artifact is required.
6.  Keep IBM credentials outside source control. Model output may also
    vary with service availability and model behavior.
7.  For repeatable analytical tests, introduce an explicit random seed,
    fixed reference date and test fixtures before comparing numerical
    outputs.

<a id="limitations"></a>

## 14. Limitations

1.  **Synthetic inputs:** the application does not currently connect to
    a smart meter, utility provider or household IoT device.
2.  **Simplified appliance model:** fixed power ratings and daily
    operating durations do not capture duty cycles, device efficiency,
    occupancy or household behavior.
3.  **Simplified tariffs:** fixed rates and a fixed peak share do not
    represent all utility billing structures.
4.  **No predictive ML model:** the repository does not train or
    evaluate a model for consumption forecasting, anomaly classification
    or optimization.
5.  **Heuristic anomaly detection:** the global z score method does not
    account for seasonality, trend, holidays or changes in household
    occupancy.
6.  **Savings assumptions:** reduction plans use fixed category weights
    and benchmark statements. They are not validated against
    intervention data.
7.  **No uncertainty intervals:** estimated consumption and savings are
    presented without statistical confidence intervals.
8.  **Limited guardrails:** phrase matching can miss novel prompt
    injection attempts and can also reject legitimate questions.
9.  **Cloud dependency:** live conversational inference requires valid
    Watsonx.ai access, correct regional configuration and service
    availability.
10. **Tariff boundary consistency:** the peak period is represented
    slightly differently in parts of the implementation and should be
    centralized.

<a id="futureimprovements"></a>

## 15. Future Improvements

1.  **Real meter integration:** ingest interval readings from a smart
    meter or utility API with user consent.
2.  **Persistent data storage:** retain household history in a database
    with clear data retention and access controls.
3.  **Calendar aware time handling:** use actual month lengths, timezone
    aware timestamps and a single tariff schedule definition.
4.  **Reproducible simulation:** add configurable seeds and fixed
    reference dates for testing.
5.  **Stronger anomaly detection:** compare observations with seasonally
    adjusted baselines and evaluate precision and recall against
    reviewed events.
6.  **Consumption forecasting:** develop a time series forecasting
    experiment using real historical readings and chronological
    validation.
7.  **Optimization engine:** formulate appliance scheduling as a
    constrained optimization problem using operating windows, comfort
    constraints and tariff periods.
8.  **Savings calibration:** estimate intervention effects from observed
    before and after consumption rather than fixed percentage
    allocations.
9.  **Automated testing:** add unit tests for energy formulas, tariff
    boundaries, tool argument validation and agent error handling.
10. **Security hardening:** add schema validation for tool arguments,
    rate limits, stronger prompt injection defenses and structured audit
    logging.
11. **Observability:** record tool latency, model errors and application
    health without logging secrets or unnecessary personal data.
12. **Evaluation framework:** assess tool selection accuracy, answer
    grounding, numerical correctness and user task completion using a
    documented test set.

<a id="conclusion"></a>

## 16. Conclusion

WattWise AI demonstrates an integrated approach to household energy
exploration through descriptive analytics, deterministic calculation
tools and a conversational AI interface. It organizes simulated
consumption into monthly, appliance and hourly views, estimates tariff
dependent costs and exposes selected analyses through IBM Watsonx.ai
function calling.

Its main engineering contribution is the separation of numerical
operations from natural language interaction. The Python modules define
the assumptions and calculations, while the agent layer makes those
capabilities accessible through questions.

The current version is a demonstration system rather than a validated
forecasting product or a live energy monitoring platform. Its synthetic
data, fixed tariff assumptions and heuristic savings calculations make
it suitable for exploring application architecture and energy analysis
workflows. Real meter integration, reproducible experiments and
systematic evaluation are the necessary next steps toward evidence based
household recommendations.

<a id="references"></a>

## 17. References

1.  IBM Watsonx.ai documentation: https://www.ibm.com/docs/en/watsonx
2.  Streamlit documentation: https://docs.streamlit.io/
3.  Pandas documentation: https://pandas.pydata.org/docs/
4.  NumPy documentation: https://numpy.org/doc/
5.  Plotly Python documentation: https://plotly.com/python/
6.  Python documentation: https://docs.python.org/3/

The source code comments attribute some savings strategy weights to US
Department of Energy residential end use data. A specific publication or
dataset citation was not included in the supplied files. Add the exact
source before treating those weights as externally verified evidence.
