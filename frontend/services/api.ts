const API_URL = process.env.NEXT_PUBLIC_API_URL

export async function getUsers() {
    const response = await fetch(`${API_URL}/api/users`,
        {
            cache : "no-store",
        }
    );

    if (!response.ok) {
        throw new Error("Error obtaining users");
    }

    return response.json();
}

export async function runDecisionTrees() {
    const response = await fetch(`${API_URL}/api/decision-trees`,
        {
            cache : "no-store",
        }
    );

    if (!response.ok) {
        throw new Error("Error running Decision Trees");
    }

    return response.json();
}

export async function runKnn() {
    const response = await fetch(`${API_URL}/api/knn`,
        {
            cache : "no-store",
        }
    );

    if (!response.ok) {
        throw new Error("Error running KNN");
    }

    return response.json();
}

export async function runKmeans() {
    const response = await fetch(`${API_URL}/api/kmeans`,
        {
            cache : "no-store",
        }
    );

    if (!response.ok) {
        throw new Error("Error running K-Means");
    }

    return response.json();
}