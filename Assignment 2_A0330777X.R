# Set directory
setwd("~/")

#Set library
library(class)      
library(rpart)      
library(rpart.plot)
library(caret)
library(dplyr)
library(ROCR)


# Import data from diabetes-dataset.csv
data = read.csv("diabetes-dataset.csv")


# Turning columns into factors
data$hypertension <- as.factor(data$hypertension)
data$heart_disease <- as.factor(data$heart_disease)
data$diabetes <- as.factor(data$diabetes)

# Re-group smoking_history column
data$smoking_history = ifelse(data$smoking_history %in% c("current", "ever", "former", "Yes"), "Yes",
                         ifelse(data$smoking_history %in% c("never", "not current", "No"), "No", "No_Info"))
# Attach data for easy
attach(data)

# Preview of data
head(data)

############## Part I EDA ###################
## 1. Diabetes ##
table(diabetes)
# 8500 diabetes patient recorded (8.5% of the total population)

## 2. Gender and Diabetes ##
# Gender
table(gender)
# Only 18 Other gender recorded, the data obtained from it might not represent everyone

# Association between them
tbl1 <- table(gender, diabetes)
ptbl1 <- prop.table(tbl1, "gender")
ptbl1
OR1 = ptbl1[1]*(1-ptbl1[2])/(ptbl1[2]*(1-ptbl1[1]))
OR1
# The proportion of people with diabetes is 7.6% for female, 9.7% in male and no recorded diabetes in other gender.
# Proportion of people with diabetes among male is a bit higher than female. 
# Other gender has the lowest diabetes proportion but only a little sample recorded in this data (18 people only)
# Odd Ratio for male and female is approximately 1.31, 31% increased risk than female if the gender is male (Small positive association)

## 3. Age and Diabetes ## 
# Age
hist(age, main = "Histogram of Age", ylab = "Proportion", col = "blue", breaks = "Sturges", probability = TRUE)
# The proportion of people by age is almost equal, a bit left skewed, and weird spike on early and old age

# Association between them
boxplot1 = boxplot(age ~ diabetes)
boxplot1$stats
length(boxplot1$out)
# Small IQR overlap, this suggests moderate positive overlap, the median of people with diabetes is also higher.
# Recorded 118 outlier, where most of them are young (0-20)

## 4. Hypertension and Diabetes ## 
# Hypertension
table(hypertension)
# Most of the people recorded doesn't have hypertension (Only 7.485% of people have hypertension)

# Association between them
tbl2 <- table(hypertension, diabetes)
ptbl2 <-prop.table(tbl2, "hypertension")
ptbl2
OR2 <- ptbl2[1,1]*ptbl2[2,2]/(ptbl2[1,2]*ptbl2[2,1])
OR2
# Proportion of people with no hypertension having diabetes is 6.9%, while people with hypertension having diabetes is 27.9%
# The odd ratio is approximately 5.195
# Individuals with hypertension have approximately 5.195 times higher odds of having diabetes compared to those without hypertension (Strong positive association)

## 5. Heart disease and Diabetes ##
# Heart disease
table(heart_disease)
# Most of the people recorded doesn't have heart_disease (Only 3.942% of people have hypertension)

# Association between them
tbl3 <- table(heart_disease, diabetes)
ptbl3 <-prop.table(tbl3, "heart_disease")
ptbl3
OR3 <- ptbl3[1,1]*ptbl3[2,2]/(ptbl3[1,2]*ptbl3[2,1])
OR3
# Proportion of people with no heart disease having diabetes is 7.5%, while people with heart disease having diabetes is 32.1%
# The odd ratio is approximately 5.82
# Individuals with heart disease have approximately 5.82 times higher odds of having diabetes compared to those without heart disease (Strong positive association)

## 6. Smoking history and Diabetes ##
# Smoking status
table(smoking_history)
# Large part of the response is "No", meanwhile there are 35816 "No Info"

# Association between them 
tbl4 <- table(smoking_history, diabetes)
ptbl4 <-prop.table(tbl4, "smoking_history")
ptbl4
OR4 <- ptbl4[1,1]*ptbl4[3,2]/(ptbl4[1,2]*ptbl4[3,1])
OR4
# Proportion of people with no smoking history having diabetes is 9.71%, meanwhile people with smoking history having diabetes is 13.29%
# The odd ratio between people with smoking history and no is 1.424
# Individual with smoking history have approximately 1.424 times higher odds of having diabetes compared to those with no smoking history (Small positive association)

## 7. BMI and Diabetes ##
# BMI
hist(bmi, main = "Histogram of BMI", ylab = "Proportion", col = "blue", breaks = "Sturges", probability = TRUE)
# The histogram is right skewed and unimodal, the bmi recorded range between 10-100, the distribution peaked at range 25-30

# Association between them
boxplot2 <- boxplot(bmi~diabetes)
boxplot2$stats
length(boxplot2$out)
# The people with diabetes has a higher median, lower quartile and upper quartile. Most likely has moderate positive association (Small IQR overlap)
# Number of outlier is 7065.

## 8. HbA1c level and Diabetes ##
# HbA1c level
hist(HbA1c_level, main = "Histogram of HbA1c level", ylab = "Proportion", col = "blue", breaks = "Sturges", probability = TRUE)
# The histogram is unusual, there is no data point for range 5-5.5 and 7.5-8.

# Association between them
boxplot3 <- boxplot(HbA1c_level~diabetes)
boxplot3$stats
length(boxplot3$out)
# The people with diabetes has a higher lower quartile, median, and upper quartile. Has a moderate to strong positive association (Small IQR overlap)
# No outliers

## 9. Blood Glucose Level and Diabetes ## 
# Blood Glucose level 
hist(blood_glucose_level, main="Histogram of Blood Glucose Level", ylab = "Proportion", col = "blue", breaks = "Sturges", probability = TRUE)
# The histogram is unusual, there is no data point for range 100-120 and 160-190.

# Association between them
boxplot4 <- boxplot(blood_glucose_level~diabetes)
boxplot4$stats
length(boxplot4$out)
# The people with diabetes has a slightly higher median than the people with no diabetes. There is small IQR overlap (Moderate positive association)
# No outliers recorded

####################### PART II Methods ########################################
## 4. Finding best version of each method ##
## Initialize ##
# Set seed 
set.seed(304)
index <- createDataPartition(data$diabetes, p = 0.3, list = FALSE)

#Training and testing data for non kNN
train <- data[-index,]
test <- data[index,]
test_res<-test[,"diabetes"]
test_input<-test[,-9]


# Below is for kNN to handle categorical data
data2 <- data # Keep original data clean
dummies <- model.matrix(~ smoking_history - 1, data = data2)
dummies2 <- model.matrix(~ gender - 1 , data = data2)
data2 <- cbind (data2, dummies, dummies2)
X <- data2[,-c(1,5,9)]
num_cols <- c("age", "bmi", "HbA1c_level", "blood_glucose_level")
X[, num_cols] <- scale(X[, num_cols])

# Response variable
Y <- data2[,"diabetes"]

# Data to train
x_train = X[-index,]
y_train = Y[-index]

# Data to test
x_test = X[index,]
y_test = Y[index]


## 1. kNN ## 
k_value = seq(1,71, by = 2)
accuracy_knn <- c()

for (i in k_value){
  y_pred <- knn(train = x_train, test = x_test, cl = y_train, k=i, prob = TRUE)
  conf_mat = table(y_test, y_pred)
  acc = (conf_mat[1,1]+conf_mat[2,2])/sum(conf_mat)
  accuracy_knn = c(accuracy_knn, acc)
}
accuracy_knn
# The highest accuracy is 0.9622667, which is achieved when k = 9




## 2. Decision Tree ##
cp_value = 10^seq(-6, -1, by = 0.5)
accuracy_dp = c()
for (i in cp_value){
  fit <- rpart(diabetes ~ age + hypertension + heart_disease + bmi + HbA1c_level+blood_glucose_level + smoking_history + gender, 
               data=train,
               method = 'class',
               control = rpart.control(cp=i),
               parms = list(split = "information")
               )
  test_pred = predict(fit, newdata=test_input, type = "class")
  conf_mat = table(test_res, test_pred)
  acc = (conf_mat[1,1]+conf_mat[2,2])/sum(conf_mat)
  accuracy_dp = c(accuracy_dp, acc)
}
accuracy_dp
# The highest accuracy is 0.9720000, achieved by multiple value of cp value, which are 10^(-3), 10^(-2.5), 10^(-2), 10^(-1.5), 10^(-1)
# Among cp values producing the highest accuracy, the largest cp was selected to ensure a simpler and more interpretable decision tree.





## 3. Logistic Regression ##
# Model 1
model1 <- glm(diabetes ~ age + hypertension + heart_disease + bmi + HbA1c_level+blood_glucose_level + smoking_history + gender,
              data = train,
              family = binomial
              )
summary(model1)
prob <- predict(model1, newdata = test_input, type = "response")
pred_class <- ifelse(prob > 0.5, 1, 0)
conf_table <- table(pred_class, test_res)
accuracy <- sum(conf_table[1,1], conf_table[2,2])/sum(conf_table)
accuracy
# In model 1, we include everything and the accuracy is 0.9614333

# Model 2 (Remove gender for having smallest z value)
model2 <- glm(diabetes ~ age + hypertension + heart_disease + bmi + HbA1c_level+blood_glucose_level + smoking_history,
              data = train,
              family = binomial
)
summary(model2)
prob <- predict(model2, newdata = test_input, type = "response")
pred_class <- ifelse(prob > 0.5, 1, 0)
conf_table <- table(pred_class, test_res)
accuracy <- sum(conf_table[1,1], conf_table[2,2])/sum(conf_table)
accuracy
# In model 2, we removed gender, the accuracy is 0.9610333

# Model 3 (Remove smoking_history for having smallest z value)
model3 <- glm(diabetes ~ age + hypertension + heart_disease + bmi + HbA1c_level+blood_glucose_level,
              data = train,
              family = binomial
)
summary(model3)
prob <- predict(model3, newdata = test_input, type = "response")
pred_class <- ifelse(prob > 0.5, 1, 0)
conf_table <- table(pred_class, test_res)
accuracy <- sum(conf_table[1,1], conf_table[2,2])/sum(conf_table)
accuracy
# In model 3, we removed smoking_history, the accuracy is 0.9608333

# Model 4 (Removing heart_disease for having the smallest z value)
model4 <- glm(diabetes ~ age + hypertension + bmi + HbA1c_level+blood_glucose_level,
              data = train,
              family = binomial
)
summary(model4)
prob <- predict(model4, newdata = test_input, type = "response")
pred_class <- ifelse(prob > 0.5, 1, 0)
conf_table <- table(pred_class, test_res)
accuracy <- sum(conf_table[1,1], conf_table[2,2])/sum(conf_table)
accuracy
# In model 4, we removed heart_disease, the accuracy is 0.9608333

# Model 5 (Removing hypertension for having smallest z value)
model5 <- glm(diabetes ~ age + bmi + HbA1c_level+blood_glucose_level,
              data = train,
              family = binomial
)
summary(model5)
prob <- predict(model5, newdata = test_input, type = "response")
pred_class <- ifelse(prob > 0.5, 1, 0)
conf_table <- table(pred_class, test_res)
accuracy <- sum(conf_table[1,1], conf_table[2,2])/sum(conf_table)
accuracy
# In model 5, we removed hypertension and the accuracy is 0.9608333

# Model 6 (Removing bmi for having smallest z value)
model6 <- glm(diabetes ~ age + HbA1c_level+blood_glucose_level,
              data = train,
              family = binomial
)
summary(model6)
prob <- predict(model6, newdata = test_input, type = "response")
pred_class <- ifelse(prob > 0.5, 1, 0)
conf_table <- table(pred_class, test_res)
accuracy <- sum(conf_table[1,1], conf_table[2,2])/sum(conf_table)
accuracy
# In model 6, we removed bmi and the accuracy is 0.958

## Overall ##
# Based on the 6 model, Model 5 is chosen because it simplifies the overall model and still has a good GOF, 
# having a slight difference with Model 1 (0.006).

## 5. Finding best classifier ##
# Data has been divided into train and test in step 4
# kNN (k=9)
y_pred <- knn(train = x_train, test = x_test, cl = y_train, k=9, prob = TRUE)
conf_mat = table(y_test, y_pred)
conf_mat
#Accuracy
accuracyknn = (conf_mat[1,1]+conf_mat[2,2])/sum(conf_mat)
accuracyknn
# 0.9622667
#TPR
tprknn = conf_mat[2,2]/sum(conf_mat[2,])
tprknn
# 0.5929412
#ROC
prob <- attr(y_pred, "prob")

prob_knn <- ifelse(y_pred == 1, prob, 1 - prob)
pred <- prediction(prob_knn, y_test)
perf_roc <- performance(pred, "tpr", "fpr")

plot(perf_roc, col = "blue", main = "ROC Curve for Different Classifiers")

#AUC
aucknn <- performance(pred, "auc")@y.values[[1]]
aucknn
#0.9311297

# DT (cp = 0.1)
fit <- rpart(diabetes ~ age + hypertension + heart_disease + bmi + HbA1c_level+blood_glucose_level + smoking_history + gender, 
             data=train,
             method = 'class',
             control = rpart.control(cp=0.1),
             parms = list(split = "information")
)
test_pred = predict(fit, newdata=test_input, type = "prob")[,2]
conf_mat = table(test_res, test_pred)
#Accuracy
accuracydp = (conf_mat[1,1]+conf_mat[2,2])/sum(conf_mat)
accuracydp 
# 0.972
#TPR
tprdp = conf_mat[2,2]/sum(conf_mat[2,])
tprdp
# 0.6705882
#ROC
dt_pred <- prediction(test_pred, test_res)
dt_perf <- performance(dt_pred, "tpr", "fpr")
plot(dt_perf, col = "red", add = TRUE)
#AUC
dt_auc <- performance(dt_pred, "auc")@y.values[[1]]
dt_auc
# 0.8352941


# LR (Model 5) #
bestmodel <- glm(diabetes ~ age + bmi + HbA1c_level+blood_glucose_level,
              data = train,
              family = binomial
)
summary(bestmodel)
prob <- predict(bestmodel, newdata = test_input, type = "response")
pred_class <- ifelse(prob > 0.5, 1, 0)
conf_table <- table(pred_class, test_res)
#Accuracy
accuracylr <- sum(conf_table[1,1], conf_table[2,2])/sum(conf_table)
accuracylr
#0.9608333
#TPR
tprlr <- conf_table[2,2]/sum(conf_table[2,])
tprlr
#0.886888
#ROC
lr_pred <- prediction(prob, test_res)

lr_perf <- performance(lr_pred, "tpr", "fpr")
plot(lr_perf, col = "green", add = TRUE)
#AUC
lr_auc <- performance(lr_pred, "auc")@y.values[[1]]
lr_auc
#0.9586474
abline(a = 0, b = 1, lty = 2)
legend("bottomright",
       legend = c("KNN", "DT","LR"),
       col = c("blue", "red","green"),
       lwd = 3)
rpart.plot(fit)


################################ Part 3: Conclusion #######################################
# From the best model available, the LR has the highest TPR and AUC, the ROC curve also demonstrate a key difference between DT and LR.
# KNN: Strong but too slow
# Decision tree, sometimes it took long time to run nested loop for cp_value and max_depth. But it is simple and no need to scale
# LR: Good ROC and Accuracy. But also sensitive to outliers.
