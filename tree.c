#include <stdio.h>
#include <stdlib.h>

#define N_features 2
#define Max_depth 3 
#define Min_sample 2 

typedef struct{
    double x[N_features];
    double y;
} Sample;

typedef struct Node{
    int feature;
    double threshold;
    double value;
    struct Node *left, *right;
} Node;

typedef struct{
    int feature;
    double threshold;
    double sse;
} Split;


static Node* make_leaf(double value){
    Node *n = malloc(sizeof(Node));
    n->feature = -1;
    n->threshold = 0;
    n->value = value;
    n->left = n->right = NULL;
    return n;
}


static double node_mean(const Sample *data, const int *idx, int n){
    double s = .0;
    for (int i = 0; i<n; i++){
        s += data[idx[i]].y;
    }
    return s/n;
}

static double node_sse(const Sample *data, const int *idx, int n){
    double mean = node_mean(data, idx, n);
    double sum = .0;
    for (int i = 0; i<n; i++){
        double diff = mean - data[idx[i]].y;
        sum += diff*diff;
    }
    return sum;
}



static Split find_best_split(const Sample *data, const int *idx, int n){
    Split best = {-1, 0, 1e300};
    int *sorted = malloc(n * sizeof(int));

    
    for (int f = 0; f < N_features; f++){
    
        for (int i = 0; i < n; i++){
            sorted[i] = idx[i]; 
        }
        
        for (int i = 0; i < n; i++){
            int key = sorted[i], j = i - 1;
            while (j >= 0 && data[sorted[j]].x[f] > data[key].x[f]){
                sorted[j+1] = sorted[j];
                --j;
            }
            sorted[j+1] = key;
        }

        for (int i = 1; i < n; i++){
            double x_left = data[sorted[i-1]].x[f], x_right = data[sorted[i]].x[f];
            if (x_left == x_right){
                continue;
            }
            double threshold = (x_left + x_right)/2;
            double sse = node_sse(data, sorted, i)  + node_sse(data, sorted+i, n-i);
            if (sse < best.sse) {
                best.feature = f;
                best.threshold = threshold;
                best.sse = sse;
            }    
        }

    }
    free (sorted);
    return best;
}


static Node* build_tree(const Sample *data, const int *idx, int n, int depth){
    if (depth == Max_depth || n < Min_sample){
        return make_leaf(node_mean(data, idx, n));
    }
    
    Split best = find_best_split(data, idx, n);
    if (best.feature == -1) {
        return make_leaf(node_mean(data, idx, n));
    }
    
    
    int *left_idx = malloc(n*sizeof(int)), *right_idx = malloc(n*sizeof(int));
    int n_left = 0, n_right = 0;
    for (int i = 0; i < n; i++){
        double k = data[idx[i]].x[best.feature];
        
        if (k < best.threshold){
            left_idx[n_left] = idx[i];
            n_left += 1;
        } else {
            right_idx[n_right] = idx[i];
            n_right += 1;
        }
    }
    
    
    Node *nodd = malloc(sizeof(Node));
    nodd -> feature = best.feature;
    nodd -> threshold = best.threshold;
    nodd -> value = 0;
    nodd -> left = build_tree(data, left_idx, n_left, depth+1);
    nodd -> right = build_tree(data, right_idx, n_right, depth+1);
    free(left_idx);
    free(right_idx);
    return nodd;
}




static double predict(const Node *node, const double *x){
    while (node -> feature != -1){
        if (x[node -> feature] < node -> threshold){
            node = node -> left;
        } else {
            node = node -> right;
        }
    }
    return node -> value;
}


static void print_tree(const Node *node, int depth){
    for (int i = 0; i < depth; i++){
        printf("    ");
    }
    
    if (node -> feature == -1){
        printf("лист %.2f\n", node -> value);
    } else {
        printf("x[%d] < %.2f?\n", node -> feature, node -> threshold);
        print_tree(node -> left, depth+1);
        print_tree(node -> right, depth+1);
    }
}


static void free_tree(Node *node){
    if (node -> feature == -1){
        free (node);
    } else {
        free_tree (node -> left);
        free_tree (node -> right);
        free (node);
    }
}



int main(){
    int n;
    scanf("%d", &n);
    Sample *data = malloc(n*sizeof(Sample));
    for (int i = 0; i < n; i++){
        for (int j = 0; j < N_features; j++){
            scanf("%lf", &data[i].x[j]);
        }
        scanf("%lf", &data[i].y);
    }
    
    
    int *idx = malloc(n*sizeof(int));
    for (int i = 0; i < n; i++){
        idx[i] = i;
    }
    
    Node *root = build_tree(data, idx, n, 0);
    print_tree(root, 0);
    
    double ss_pred = .0;
    double sum_price = .0;
    double pr1 = 0;
    for (int i = 0; i < n; i++){
        pr1 = predict(root, data[i].x);
        sum_price += data[i].y;
        ss_pred += (data[i].y - pr1)*(data[i].y - pr1);
    }
    double mse = ss_pred/n;
    double mean_price = sum_price/n;
    double ss_mean = 0;
    for (int i = 0; i < n; i++){
        ss_mean += (data[i].y - mean_price)*(data[i].y - mean_price);
    }
    double r2 = 0;
    r2 = 1 - (ss_pred/ss_mean);
    
    printf("mse = %.4f, r2 = %.4f\n", mse, r2);
    
    free_tree(root);
    free(idx);
    free(data);
    
    return 0;
}










