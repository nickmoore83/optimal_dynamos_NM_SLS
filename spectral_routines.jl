# July 2025
#= Goal: Rewrite the dynamo routines so that I  an more efficiently
sample and optimize over the space of Fourier modes. Probably the biggest savings
is enforcing the div-free constraint for each Fourier mode. Also, I want to draw
the ordered pairs (k_1,k_2) in increasing order of k^2 = k1^2 + k2^2.

Remember: For a vector field, A_modes[(0,0)] actually represents 1/2 * Ahat_0.
=#

using Test, LinearAlgebra, StatsBase

# Apply a Krasny filter by zeroing modes with small magnitude.
function krasny_filter!(w_modes::Dict; thresh::Real=1e-6)
	for (k_tup, wh) in w_modes
		modified = false
		for i=1:3
			if abs(real(wh[i])) < thresh 
				wh[i] = imag(wh[i])*im
				modified = true
			end
			if abs(imag(wh[i])) < thresh 
				wh[i] = real(wh[i]) + 0.0*im
				modified = true
			end
		end
		modified ? w_modes[k_tup] = wh : 0
	end
	return w_modes
end

# Get all ordered pairs (k1,k2) with k1^2+k2^2 <= ksq in order of increasing k^2.
function get_kset(ksq::Int)
	## Get the kset for all smaller values of ksq.
	kset = []
	if ksq > 1
		kset = get_kset(ksq-1)
	end
	
	## Get the kset for the specified value of ksq.
	# Case 0: If ksq = 1, include the (0,0) mode
	if ksq == 1
		push!(kset, (0,0))
	end
	
	# Case 1: k1 = 0 or k2 = 0
	# Include (0,kmax) and (kmax,0) if kmax is an integer
	kmax = floor(Int, sqrt(ksq))
	if kmax^2 == ksq
		push!(kset, (0,kmax), (kmax,0))
	end

	# Case 2: both k1 and k2 > 0
	# There is at most one new pair of (k1,k2) that lies inside
	# the radius of kmax and was not included in the previous ksq set.
	for k1 = 1:kmax
		k2 = floor(Int, sqrt(ksq - k1^2))
		if !((k1,k2) in kset)
			push!(kset, (k1,k2), (k1,-k2))
		end
	end
	return kset
end

# Compute the weighted norm of a vector field.
# wnorm = w * 0.5*|u|^2 + (1-w) * 0.5*|curl u|^2
function weighted_norm(u_modes::Dict, weight::Real)
	# Compute the norm in spectral space using Parseval.
	val = 0.
	for ((k1,k2), uh) in u_modes
		# Account for the unusual convection for (0,0) mode
		if (k1,k2)==(0,0)
			val += weight*2*dot(uh,uh)
		else
			# Coefficients of omega = curl u (imaginary unit does not matter).
			omhat = cross([k1,k2,0], uh)
			# Parseval: 1/(2*pi) int |f(x)|^2 dx = sum_k |fhat_k|^2
			# Note: There is no 0.5 to account for the conjugate modes.
			val += weight*dot(uh,uh) + (1-weight)*dot(omhat,omhat)
		end
	end
	@test imag(val) < 10*eps(abs(val))
	return sqrt(abs(val))
end

# Normalize the vector field using the weighted norm.
function normalize_modes!(A_modes::Dict; weight)
	wnorm = max(weighted_norm(A_modes, weight), 1e-8)
	for k in keys(A_modes)
		A_modes[k] /= wnorm
	end
	return A_modes
end

# Construct a single divergence-free mode from two complex numbers.
#= Note on ratio
- If ratio is 1, then the combined horizontal field has statistically
	the same magnitude as the vertical component.
- If ratio is 2, then the combined horizontal field has statistically
double the square magnitude of the vertical component, which seems correct
but is strange for shear flows, e.g. (1,0) or (0,1). =#
function divfree_mode(k1,k2,z1,z2)
	ratio = 1 # Set ratio equal 1 or 2.	
	z1 *= sqrt(ratio/(k1^2+k2^2))
	return [k2*z1, -k1*z1, z2]
end

# Construct the Fourier modes of a div-free vector field from a list of coefficients.
# The resulting vector field is div-free, mean zero, and normalized.
function make_B_modes(k_tuples, coeff_list)
	# Check the number of coefficients is correct.
	@test length(coeff_list) == 4*length(k_tuples) - 3

	# Construct the modes.
	B_modes = Dict(ktup => zeros(ComplexF64,3) for ktup in k_tuples)
	z1 = z2 = im*0.; idx = 1
	for (k1,k2) in k_tuples
		# Fill the zero-mode or not.
		if (k1,k2)==(0,0)
			B_modes[(k1,k2)] = [coeff_list[idx], coeff_list[idx+1], coeff_list[idx+2]]
			idx +=3
		else
			# For modes (0,1) and (1,0), use translations to eliminate a dof.
			if (k1,k2)==(0,1) || (k1,k2)==(1,0)
				z1 = coeff_list[idx] + im*0.
				idx += 1
			# Otherwise, use both real and imaginary parts.
			else
				z1 = coeff_list[idx] + im*coeff_list[idx+1]
				idx += 2
			end
			z2 = coeff_list[idx] + im*coeff_list[idx+1]
			idx += 2				
			B_modes[(k1,k2)] = divfree_mode(k1,k2,z1,z2)
		end
	end
	# Make sure that we have used all of the magnitudes and phases.
	@test idx == lastindex(coeff_list)+1
	# Normalize and return.
	return normalize_modes!(B_modes, weight=1.0)
end


# Make a 2D grid: x,y in [0,2*pi)^2
function get_xy_grid(N)
	h = 2*pi/N
	int_grid = collect(0:N-1) * ones(N)'
	return h*int_grid, h*int_grid'
end

# Evaluate the Fourier series in physical space through brute summation.
function eval_modes(v_modes::Dict, N::Int)
	x,y = get_xy_grid(N)
	vfield = zeros(Float64, N, N, 3)
	for ((k1,k2), vh) in v_modes
		# Precompute e^(ikx)
		exp_ikx = exp.(im*(k1*x+k2*y))
		for i in 1:3
			vfield[:,:,i] .+= 2*real.(vh[i]*exp_ikx)
		end
	end
	return vfield
end

# Obtain the Fourier modes from function values.
function get_modes(Avals, ksq)
	@test size(Avals,1) == size(Avals,2)
	x,y = get_xy_grid(size(Avals,1))
	k_tuples = get_kset(ksq)

	A_modes = Dict(ktup => zeros(ComplexF64,3) for ktup in k_tuples)
	Ah = zeros(ComplexF64,3)
	for (k1,k2) in k_tuples
		exp_ikx = exp.(-im*(k1*x+k2*y))
		for i in 1:3
			Ah[i] = mean(Avals[:,:,i].*exp_ikx)
		end
		if k1==0 && k2==0
			Ah *= 0.5
		end
		A_modes[(k1,k2)] = Ah[:]
	end
	krasny_filter!(A_modes)
	return A_modes
end


# Include a new mode in the dictionary w_modes.
#function include_mode!(k_tup, w_hat, w_modes)
function include_mode!(k_tups, k_tup, w_hats, w_hat)
	if k_tup in k_tups
		idx = findfirst(isequal(k_tup), k_tups)
		w_hats[idx] += w_hat
		#w_modes[k_tup] = w_modes[k_tup] .+ w_hat[:]
	else
		push!(k_tups, k_tup)
		push!(w_hats, w_hat)
		#w_modes[k_tup] = w_hat[:]
	end
end

# Compute the cross product of u and v in spectral space using dictionaries.
function cross_modes(u_modes::Dict, v_modes::Dict)
	# Initialize vectors for k_tups and w_hats.
	k_tups = [(0,0)]
	w_hats = [zeros(ComplexF64,3)]

	# Loop over all Fourier components of u and v to compute the cross product.
	# (u + conj(u)) X (v + conj(v))
	for ((n1,n2), uh) in u_modes
		for ((m1,m2), vh) in v_modes

			# The first terms: u X v
			(k1,k2) = (n1+m1, n2+m2)
			w_hat = cross(uh,vh)
			include_mode!(k_tups, (k1,k2), w_hats, w_hat)

			# The conjugate terms: u X conj(v) 
			(k1,k2) = (n1-m1, n2-m2)
			w_hat = cross(uh,conj(vh))
			# If (k1,k2) lies in the left half plane or lower imaginary strip, 
			# include the computed term in the (-k1,-k2) mode using the conjugate property.
			if k1<0 || (k1==0 && k2<0)
				(k1,k2) = (-k1,-k2)
				w_hat = conj(w_hat)
			end			
			include_mode!(k_tups, (k1,k2), w_hats, w_hat)			
		end
	end
	#= Remove the imaginary part of (0,0) mode because it would be removed 
	when complex conjugate is added. =#
	idx = findfirst(isequal((0,0)), k_tups)
	w_hats[idx] = real.(w_hats[idx]) .+ 0*im
	# Return the w_modes in dictionary form.
	return Dict(k_tups .=> w_hats)
end


# Compute the curl of a vector field using dictionaries.
function get_curl(B_modes::Dict)
	# Initialize a dictionary for the curl, j = curl B.
	j_modes = Dict(ktup => zeros(ComplexF64,3) for ktup in keys(B_modes))
	# Compute the curl of B.
	for ((k1,k2), Bh) in B_modes
		j_modes[(k1,k2)] = im.*[k2*Bh[3], -k1*Bh[3], k1*Bh[2]-k2*Bh[1]]
	end
	return j_modes
end

# Compute the mean value of a dot product of two fields.
function mean_dot(u_modes::Dict, v_modes::Dict)
	# Identify the field with fewer modes to be the first.
	if length(keys(u_modes)) <= length(keys(v_modes))
		a_modes = u_modes
		b_modes = v_modes
	else
		a_modes = v_modes
		b_modes = u_modes
	end
	# Compute the mean of the dot product a * b.
	val = 0.
	for ((k1,k2), ah) in a_modes
		bh = b_modes[(k1,k2)]
		# Note: the conjugate of the second entry is built into Julia's dot.
		term = 2*real(dot(ah, bh))
		# Double the term for (0,0) mode due to <a dot b>
		(k1==0 && k2==0) ? term *= 2 : 0
		val += term
	end
	return val
end

#-------------------------------------------#
# The data structure of field variables
mutable struct FieldVars
	#B_coeffs::Vector
	B_modes::Dict
	j_modes::Dict
	u_opt_modes::Dict
	Mdot_opt::Real
end

# Compute the main form of Mdot:
# Mdot = - < u * (j X B) - Rm^-1 |j|^2> with Rm^-1 = 0.
get_Mdot(u_modes::Dict, fvars::FieldVars) = 
	-mean_dot(u_modes, cross_modes(fvars.j_modes, fvars.B_modes))

# Remove the divergence of a vector field spectrally by projection.
function remove_div!(A_modes::Dict)
	for ((k1,k2), Ah) in A_modes
		if !(k1==0 && k2==0)
			ksq = k1^2 + k2^2
			im_times_phat = (k1*Ah[1]+k2*Ah[2])/ksq
			A_modes[(k1,k2)] = Ah .- im_times_phat*[k1,k2,0]
		end
	end
	return A_modes
end

#= Solve for the velocity field that optimizes magnetic energy growth
subject to fixed weighted average of energy and enstrophy.=#
function opt_vel_solve(B_modes::Dict, j_modes::Dict, weight=0.5)
	# Calculate the modes of the div-free Lorentz force.
	Lforce_modes = remove_div!( cross_modes(j_modes, B_modes) )
	# Initialize a dictionary for the optimal velocity modes.
	u_opt_modes = Dict(ktup => zeros(ComplexF64,3) for ktup in keys(Lforce_modes))

	for ((k1,k2), Lh) in Lforce_modes
		# The symbol of the differential operator in Fourier space.
		symbol = weight + (1-weight)*(k1^2+k2^2)
		# symbol = max(symbol, 1e-6) # Might need this if operator is singular.
		
		# Compute the Fourier modes of u_opt and update.
		u_opt_modes[(k1,k2)] = -Lh/symbol
		# Could use this to test divergence: .+ 0.001*randn(ComplexF64,3)
	end
	# Normalize and return.
	return normalize_modes!(u_opt_modes, weight=weight)
end

# Truncate the modes using k_tups
function truncate_modes(A_modes::Dict, k_tups, weight=0.5)
	A_trunc = Dict(ktup => A_modes[ktup] for ktup in k_tups)
	return normalize_modes!(A_trunc, weight=weight)
end

# Create fvars containing B_modes, j_modes, u_opt_modes, Mdot_opt
function make_fvars(k_tups::Vector, B_modes::Dict; truncation::Bool)
	# Compute B_modes, j_modes, and u_opt_modes.
	j_modes = get_curl(B_modes)	
	u_opt_modes = opt_vel_solve(B_modes, j_modes)
	truncation ? u_opt_modes = truncate_modes(u_opt_modes, k_tups) : 0
	# Create fvars.
	fvars = FieldVars(B_modes, j_modes, u_opt_modes, NaN)	
	fvars.Mdot_opt = get_Mdot(u_opt_modes, fvars)
	return fvars
end

# Create fvars containing B_modes, j_modes, u_opt_modes, Mdot_opt
function make_fvars(k_tups::Vector, B_coeffs::Vector; truncation::Bool)
	B_modes = make_B_modes(k_tups, B_coeffs)
	return make_fvars(k_tups, B_modes; truncation)
end
