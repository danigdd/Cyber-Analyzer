# Data flow

In our project, the data flow will be the following:

1. The user requests an analysis
2. Next.js sends a request to the backend
3. Python obtains the dataset
4. Python executes the ML algorithms
5. Python generates metrics and results
6. The results are stored in the DB
7. Next.js shows the results and the public link