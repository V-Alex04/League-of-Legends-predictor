import java.io.BufferedReader;
import java.io.FileNotFoundException;
import java.io.FileReader;
import java.io.IOException;
import java.lang.reflect.Array;
import java.util.Arrays;
import java.util.HashSet;
import java.util.Random;

class Perceptron {
    double[] weights;
    double bias;
    double learningRate = 0.1;

    public Perceptron(int inputSize) {
        weights = new double[inputSize];
        // Initialize weights with random values between -0.5 and 0.5
        for (int i = 0; i < inputSize; i++) {
            weights[i] = Math.random() - 0.5;
        }
        // Initialize bias with a random value
        bias = Math.random() - 0.5;
    }

    public int predict(double[] inputs) {
        double sum = bias;
        for (int i = 0; i < inputs.length; i++) {
            sum += inputs[i] * weights[i];
        }
        return (sum > 0) ? 1 : 0; // Step Activation function
    }

    public void train(double[] inputs, double target) {
        int prediction = predict(inputs);
        double error = target - prediction;
        // Update weights
        for (int i = 0; i < weights.length; i++) {
            weights[i] += error * inputs[i] * learningRate;
        }
        // Update bias
        bias += error * learningRate;
    }
    //Genetic evolution code
    public Perceptron (int inputSize, Perceptron parent1, Perceptron parent2) {
        weights = new double[inputSize];
        for (int i = 0; i < weights.length; i++) {
            weights[i] = (parent1.weights[i] + parent2.weights[i])/2;
            //Mutation
            if(Math.random() < 0.01) {
                weights[i] = mutate(weights[i]);
            }
        }
        bias = (parent1.bias + parent2.bias)/2;
    }
    public double error(double[] inputs, double target) {
        double output = gOutput(inputs);
        double error = target - output;
        return error * error;
    }

    public double gOutput(double[] inputs) {
        double sum = bias;
        for (int i = 0; i < inputs.length; i++) {
            sum += inputs[i] * weights[i];
        }

        return (1/(1+Math.exp(-sum)));

    }
    public int gPredict(double output) {
        return (output > 0) ? 1 : 0;
    }
    public double mutate(double weight) {
        return weight + Math.random() - 0.5;
    }
}

class Population {
    Perceptron[] perceptrons;
    int population;
    public Population(int population, double[][] trainingData) {
        this.population = population;
        perceptrons = new Perceptron[population];
        for (int i = 0; i < perceptrons.length; i++) {
            perceptrons[i] = new Perceptron(trainingData[0].length);
        }
    }
    //Have each perceptron calculate entire set first and calculate total error then evolve?
    //Training by finding the error of each perceptron on a set, taking the lowest error
    //and populating new generation
    public void train(double[] inputs, double target) {
        Perceptron[] newGen = new Perceptron[perceptrons.length];
        for (int i = 0; i < (perceptrons.length)/2; i++) {
            if(perceptrons[(i*2)].error(inputs, target) < perceptrons[(i*2)+1].error(inputs, target)) {
                newGen[i] = perceptrons[(i*2)];
            } else {
                newGen[i] = perceptrons[(i*2)+1];
            }
            //Mutation
            if (Math.random() < 0.01) {
                newGen[i].weights[(int)(Math.random()* newGen[i].weights.length)] += Math.random() - 0.5;
            }
        }
        for (int i = perceptrons.length/2; i < perceptrons.length; i++) {
            newGen[i] = crossOver(newGen);
        }
        perceptrons = newGen;
    }

    public Perceptron crossOver(Perceptron[] newGen) {
        //Tends towards all having the same weight, resulting in less diverse population to explore options
        Perceptron parent1 = newGen[(int)(Math.random() * (newGen.length/2))];
        Perceptron parent2 = perceptrons[(int)(Math.random() * (perceptrons.length))];
        return new Perceptron(parent1.weights.length, parent1, parent2);
    }
}

public class Main {
    public static void main(String[] args) throws FileNotFoundException {

        int trainingDataSize = 6000;
        int testDataSize = 9879 - trainingDataSize;
        String fileName = "LeagueDateSet.csv";
        double[][] trainingData = new double[trainingDataSize][38];
        double[] targets = new double[trainingDataSize];
        double[][] testData = new double[testDataSize][38];
        double[] testTargets = new double[testDataSize];

        //Creating the datasets
        try(BufferedReader br = new BufferedReader(new FileReader(fileName))) {
            String line;
            br.readLine();
            for (int i = 0; i < trainingDataSize && (line = br.readLine()) != null; i++) {
                String[] data = line.split(",");
                targets[i] = Double.parseDouble(data[1]);
                for (int j = 2; j < data.length; j++) {
                    trainingData[i][j-2] = Double.parseDouble(data[j]);
                }

            }
            //System.out.println(Arrays.deepToString(trainingData));
            //System.out.println(Arrays.toString(targets));
            for (int i = 0; i < testDataSize && (line = br.readLine()) != null; i++) {
                String[] data = line.split(",");
                testTargets[i] = Double.parseDouble(data[1]);
                for (int j = 2; j < data.length; j++) {
                    testData[i][j-2] = Double.parseDouble(data[j]);
                }
            }
        } catch (IOException e) {
            throw new RuntimeException(e);
        }

        float correct = 0;
        float trainCorrect = 0;
        int population = 20;
        int cycle = 0;
        double startTime;
        double endTime;
        double time;

        // Create a perceptron

        Perceptron perceptron = new Perceptron(trainingData[0].length);

        // Train the perceptron
        //System.out.println(Arrays.toString(perceptron.weights));
        startTime = System.currentTimeMillis();
        for (int epoch = 0; epoch < 1000; epoch++)
        /*while (trainCorrect/(float)(trainingDataSize) < .8)*/ {
            trainCorrect = 0;
            for (int i = 0; i < trainingData.length; i++) {
                perceptron.train(trainingData[i], targets[i]);
                if (perceptron.predict(trainingData[i]) == targets[i]) {
                    trainCorrect++;
                }
                cycle++;

            }
            if (cycle % 100 == 0) {
                //System.out.println("Perceptron Standard Training accuracy: " + trainCorrect/(float)(trainingDataSize));
                //System.out.println(trainCorrect);
            }
        }
        endTime = System.currentTimeMillis();
        time = endTime - startTime;
        //System.out.println(Arrays.toString(perceptron.weights));
        System.out.println("Perceptron Standard Training accuracy: " + trainCorrect/(float)(trainingDataSize));
        System.out.println(time + "ms");
        // Test the perceptron

        for (int i = 0; i < testData.length; i++) {
            int prediction = perceptron.predict(testData[i]);
            //System.out.println("Test " + (i + 1) + ": " + (prediction == 1 ? "Blue won" : "Blue lost"));
            if (prediction == (testTargets[i])) {
                correct++;
            }
        }

        System.out.println("Perceptron Standard Test Accuracy: " + correct/ (float)testData.length);


        Population generation = new Population(population, trainingData);

        int index = 0;
        correct = 0;
        trainCorrect = 0;
        cycle = 0;

        startTime = System.currentTimeMillis();
        for (int epoch = 0; epoch < 1000; epoch++)
        /*while (trainCorrect/(float)(trainingDataSize) < .73)*/ {
            trainCorrect = 0;
            for (int i = 0; i < trainingDataSize; i++) {
                generation.train(trainingData[i], targets[i]);

                double lowestError = Integer.MAX_VALUE;
                for(int j = 0; j < generation.perceptrons.length; j++) {
                    double error = generation.perceptrons[j].error(trainingData[i], targets[i]);
                    if(error < lowestError) {
                        index = j;
                        lowestError = error;
                    }
                }
                double output = generation.perceptrons[index].gOutput(trainingData[i]);
                if (generation.perceptrons[index].gPredict(output) == targets[i]) {
                    trainCorrect++;
                }
            }
            cycle++;

            if (cycle % 100 == 0) {
                System.out.println("Perceptron 2 Training accuracy: " + trainCorrect/(float)(trainingDataSize));
                //System.out.println(trainCorrect);
            }

        }
        endTime = System.currentTimeMillis();
        time = endTime - startTime;
        System.out.println("Perceptron Evolutionary Training accuracy: " + trainCorrect/(float)(trainingDataSize));
        System.out.println(time + "ms");

        for (int i = 0; i < testData.length; i++) {
            double output = generation.perceptrons[index].gOutput(testData[i]);
            int prediction =  generation.perceptrons[index].gPredict(output);
            if (prediction == testTargets[i]) {
                correct++;
            }
        }
        //System.out.println(Arrays.toString(generation.perceptrons[index].weights));
        System.out.println("Perceptron Evolutionary Test Accuracy: " + correct/ (float)testData.length);

    }
}

