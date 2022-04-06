using DelimitedFiles
using Statistics
using Flux
using Flux: Chain, Dense, Losses, params, ADAM, sigmoid, identity, softmax

dataset = readdlm("iris.data",',');

inputs = dataset[:,1:4];
inputs = convert(Array{Float32,2}, inputs);
targets = dataset[:,5];
classes = unique(targets);

#### Funciones de OneHotEncoding ####
function oneHotEncoding(features, classes)
	if length(classes) > 2
		onehot = Array{Bool,2}(undef,length(features),length(classes))
		for i = 1:length(classes)
			onehot[:,i] = classes[i].==features
		end
	else
		onehot = classes[1].==features
	end
	return onehot
end

function oneHotEncoding(features)
	classes = unique(features)
	if length(classes) > 2
		onehot = Array{Bool,2}(undef,length(features),length(classes))
		for i = 1:length(classes)
			onehot[:,i] = classes[i].==features
		end
	else
		onehot = classes[1].==features
	end
	return onehot
end

onehot = oneHotEncoding(targets, classes)
onehot = oneHotEncoding(targets)
##########################################

#### Funciones de calcular parámetros ####

function calculateZeroMeanNormalizationParametes(input::AbstractArray{<:Real, 2})
	return (mean(input, dims=1), std(input, dims=1))
end

# calculateZeroMeanNormalizationParametes(inputs)

function calculateMinMaxNormalizationParametes(input::AbstractArray{<:Real, 2})
	return (minimum(input, dims=1), maximum(input, dims=1))
end

# calculateMinMaxNormalizationParametes(inputs)
###########################################

#### Funciones de normalizacion MinMax ####

# TODO Modificar array original
function normalizeMinMax!(input::AbstractArray{<:Real, 2}, min_max_params::NTuple{2, AbstractArray{<:Real, 2}})
	min = min_max_params[1]
	max = min_max_params[2]
	input = (input.-min) ./ (max - min)
	return input
end

function normalizeMinMax!(input::AbstractArray{<:Real, 2})
	min, max = calculateMinMaxNormalizationParametes(input)
	input = (input.-min) ./ (max - min)
	return input
end

function normalizeMinMax(input::AbstractArray{<:Real, 2}, min_max_params::NTuple{2, AbstractArray{<:Real, 2}})
	output = deepcopy(input)
	normalizeMinMax!(output, min_max_params)
	return output
end

function normalizeMinMax(input::AbstractArray{<:Real, 2})
	output = deepcopy(input)
	normalizeMinMax!(output)
	return output
end

inputs_copy = deepcopy(inputs)

temp_output = normalizeMinMax(inputs, calculateMinMaxNormalizationParametes(inputs))
temp_output == normalizeMinMax(inputs)
inputs_copy == inputs # inputs unchanged
normalizeMinMax!(inputs, calculateMinMaxNormalizationParametes(inputs))
inputs == normalizeMinMax!(inputs) #TODO fix
inputs_copy != inputs # inputs changed #TODO fix
temp_output == inputs # Deberia ser el mismo

##########################################

#### Funciones de normalizacion ZeroMean ####

# TODO Modificar array original
function normalizeZeroMean!(input::AbstractArray{<:Real, 2}, mean_std_params::NTuple{2, AbstractArray{<:Real, 2}})
	mean = mean_std_params[1]
	std = mean_std_params[2]
	input = (input.-mean) ./ std
	return input
end

function normalizeZeroMean!(input::AbstractArray{<:Real, 2})
	mean, std = calculateZeroMeanNormalizationParametes(input)
	input = (input.-mean) ./ std
	return input
end

function normalizeZeroMean(input::AbstractArray{<:Real, 2}, mean_std_params::NTuple{2, AbstractArray{<:Real, 2}})
	output = deepcopy(input)
	normalizeZeroMean!(output, mean_std_params)
	return output
end

function normalizeZeroMean(input::AbstractArray{<:Real, 2})
	output = deepcopy(input)
	normalizeZeroMean!(output)
	return output
end

inputs_copy = deepcopy(inputs)normalizeZeroMean

temp_output = normalizeZeroMean(inputs, calculateZeroMeanNormalizationParametes(inputs))
temp_output == normalizeZeroMean(inputs)
inputs_copy == inputs # inputs unchanged
normalizeZeroMean!(inputs, calculateZeroMeanNormalizationParametes(inputs))
inputs == normalizeZeroMean!(inputs) #TODO fix
inputs_copy != inputs # inputs changed #TODO fix
temp_output == inputs # Deberia ser el mismo

#############################################

#### Classify Outputs ####

function classifyOutputs(outputs::AbstractArray{<:Real, 2}, threshold=0.5)
	if size(outputs, 2) > 2
		ret = falses(size(outputs))
		_, indexes = findmax(outputs, dims=2)
		ret[indexes] .= true
		return ret
	else
		return outputs .>= threshold
	end
end
classified = classifyOutputs(raw_ann_output')
count(i->(i==1), classified[:,1])
count(i->(i==1), classified[:,2])
count(i->(i==1), classified[:,3])
#############################################

#### Accuracy ####

function accuracy(targets::AbstractArray{Bool, 1}, outputs::AbstractArray{Bool, 1})
	return mean(targets.==outputs)
end

function accuracy(targets::AbstractArray{Bool, 2}, outputs::AbstractArray{Bool, 2})
	return mean(targets.==outputs)
end

function accuracy(targets::AbstractArray{Bool, 1}, outputs::AbstractArray{<:Real, 1})
	#TODO
end

function accuracy(targets::AbstractArray{Bool, 2}, outputs::AbstractArray{<:Real, 2})
	#TODO
end
#############################################

function denormalize(elem, mean, std)
	elem * std + mean
end


# TODO Reecode
new_inputs = Array{Float32, 2}(undef, size(inputs))
for i in 1:size(inputs,2)
	new_inputs[:,i] = normalize.(inputs[:,i], input_mean[i], input_std[i])
end

denormalized_inputs = Array{Float32,2}(undef, size(inputs))
for i in 1:size(inputs,2)
	denormalized_inputs[:,i] = denormalize.(new_inputs[:,i], input_mean[i], input_std[i])
end


# targets = [f == e for e in targets,f in classes];
# print(targets)

# ANN
# Ena la ultima capa usar función:
# identity - problemas de regresión
# sigmoidal - problemas de clasificacion

ann = Chain(
    Dense(4, 6, sigmoid),
    Dense(6, 3, identity),
	softmax
)

# mse en regresión
# crossentropy en clasificacion
loss(x, y) = (size(y, 1) == 1) ? Losses.binarycrossentropy(ann(x), y) : Losses.crossentropy(ann(x), y)
learningRate = 0.01

# Prueba que la red neuronal funciona
ann(new_inputs')

# Es necesario iterar el entrenamiento en un bucle
Flux.train!(loss, params(ann), [(new_inputs', onehot')], ADAM(learningRate))

raw_ann_output = ann(new_inputs')
onehot'